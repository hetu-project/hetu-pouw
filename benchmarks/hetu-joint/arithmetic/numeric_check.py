"""Standalone checks of integer dot products on finite E4M3FN inputs.

Run with Python 3.9+ using only the standard library. No data files are needed.
The comparison ends at the exact integer sum, before external scaling or rounding.
"""
from fractions import Fraction
from itertools import product


def decode(byte):
    """Return 512 times the represented value. Reject both NaN bit patterns."""
    sign = -1 if byte & 128 else 1
    exponent, fraction = divmod(byte & 127, 8)
    if exponent == 15 and fraction == 7:
        raise ValueError("E4M3FN NaN")
    if exponent == 0:
        return sign * fraction
    return sign * ((8 + fraction) << (exponent - 1))


def alphabet():
    values = []
    for byte in range(256):
        try:
            h = decode(byte)
        except ValueError:
            assert byte in (127, 255)
            continue
        # Cross-check the integer decoder via the exact rational FP8 value.
        e, m = (byte >> 3) & 15, byte & 7
        fp = (int(e != 0) + Fraction(m, 8)) * Fraction(2) ** (max(e, 1) - 7)
        assert h == (512 if byte < 128 else -512) * fp
        values.append(h)
    assert len(values) == 254 and len(set(values)) == 253
    assert values.count(0) == 2 and max(values) == -min(values) == 229376
    return values


def symmetric(x, bits, scale):
    """v13. Keep a whole coordinate or move it entirely to the correction."""
    r = 1 << bits
    a, c = r // 2 - 1, r // 2 + 1
    t = x // scale if x % scale == 0 and abs(x) < scale * r * r // 2 else 0
    d = (a * t + r // 2) % r - r // 2
    v = (t - a * d) // r
    u = v + d
    assert a*u + c*v == t and all(-r//2 <= z < r//2 for z in (u, v, d))
    return u, v, d, scale*t, x - scale*t


def digits(z, weight):
    """v15/v16. Solve for the third digit first, breaking ties by the first."""
    # z = 16*u + 239*d, where d = u+v on the left and u-v on the right.
    feasible = []
    for d in range(-128, 128):
        u, rem = divmod(z - 239*d, 16)
        v = u - d if weight else d - u
        if rem == 0 and -128 <= u < 128 and -128 <= v < 128:
            feasible.append((abs(d), u, v, d))
    assert feasible, (z, weight)
    _, u, v, d = min(feasible)
    assert z == 255*u + (-239 if weight else 239)*v
    return u, v, d


def activation(x, t):
    """v15 uses t=1. v16 also allows 2, 4, 8 with two disjoint tails."""
    high, low = abs(x) > 30720*t, x % t != 0
    assert not (high and low)
    y = 0 if high or low else x // t
    h, l = x // 4096 if high else 0, x if low else 0
    assert x == t*y + 4096*h + l and abs(h) <= 56 and abs(l) <= 60
    assert t != 8 or h == 0
    return (*digits(y - 8, False), h, l)


def weight(w, g):
    main = w if w % g == 0 else 0
    assert abs(w - main) < 512
    return (*digits(main // g, True), main, w - main)


def vectors(values):
    """Include sign cancellation, simultaneous exceptions and short list tails."""
    limit = max(values)
    yield [0], [-limit]
    yield [limit], [1]
    yield [7, -7], [1, 1]
    yield [32768, -30720, 65536, 7, -1], [1, 8, 64, -64, 1]
    for k in (1, 2, 3, 4):
        yield [120]*k, [8]*k
    yield values, list(reversed(values))
    yield [limit]*8960, [-limit]*8960
    yield [limit, -limit]*4480, [limit]*8960
    for k in (17, 257, 1024, 2048, 4864, 6144, 8960):
        yield ([values[(73*i + 19) % 254] for i in range(k)],
               [values[(47*i + 11 + i//254) % 254] for i in range(k)])


def dot(xs, ws):
    assert len(xs) == len(ws)
    return sum(x*w for x, w in zip(xs, ws))


def planes(left, right, sparse):
    # Accumulate the three component dot products separately before recombination.
    sums = [dot(a, b) for a, b in zip(left[:3], right[:3])]
    assert all(-(1 << 31) <= s < (1 << 31) for s in sums)
    if sparse:
        # Gather only the coordinates selected by the weight's third digit.
        records = [(i, d) for i, d in enumerate(right[2]) if d]
        records.extend([(0, 0)] * (-len(records) % 4))
        gathered = sum(left[2][i]*d for i, d in records)
        assert gathered == sums[2]
        sums[2] = gathered
    return sums


def verify_symmetric(values, cases, bits):
    r = 1 << bits
    a, c = r//2 - 1, r//2 + 1
    tables = {1 << i: {x: symmetric(x, bits, 1 << i) for x in set(values)}
              for i in range(20 - 2*bits)}
    peak = max(abs(z) for tab in tables.values() for row in tab.values() for z in row[:2])
    assert peak == {7: 60, 8: 120}[bits]
    singles = dots = 0
    for sx, sw in product(tables, repeat=2):
        tx, tw = tables[sx], tables[sw]
        for x in values:
            u, v, d, xm, ex = tx[x]
            for w in values:
                U, V, D, wm, ew = tw[w]
                main = sx*sw*(r*a*u*U + r*c*v*V - a*c*d*D)
                assert main == xm*wm
                assert main + ex*w + xm*ew == x*w, (bits, sx, sw, x, w)
                singles += 1
        for xs, ws, expected in cases:
            left, right = list(zip(*map(tx.get, xs))), list(zip(*map(tw.get, ws)))
            p, q, z = planes(left, right, False)
            main = (a*r*p + c*r*q - a*c*z)*sx*sw
            cx = sum(e*ws[i] for i, e in enumerate(left[4]) if e)
            cw = sum(left[3][i]*e for i, e in enumerate(right[4]) if e)
            assert main + cx + cw == expected, (bits, sx, sw, len(xs))
            dots += 1
    return singles, dots


def verify_lists(values, cases, t):
    tx = {x: activation(x, t) for x in set(values)}
    counts = tuple(sum(bool(tx[x][i]) for x in values) for i in (3, 4))
    assert counts == {1: (46, 0), 2: (30, 16), 4: (14, 32), 8: (0, 48)}[t]
    singles = dots = 0
    for g in (8, 16, 32, 64):
        tw = {w: weight(w, g) for w in set(values)}
        for x in values:
            u, v, p, h, l = tx[x]
            for w in values:
                U, V, D, wm, ew = tw[w]
                main = t*(g*(4080*u*U + 3824*v*V + 60945*p*D) + 8*wm)
                assert main + (4096*h + l)*wm + x*ew == x*w, (t, g, x, w)
                singles += 1
        for xs, ws, expected in cases:
            left, right = list(zip(*map(tx.get, xs))), list(zip(*map(tw.get, ws)))
            p, q, z = planes(left, right, True)
            main = t*g*(4080*p + 3824*q + 60945*z)
            offset = 8*t*sum(right[3])
            high = sum(4096*h*right[3][i] for i, h in enumerate(left[3]) if h)
            low = sum(l*right[3][i] for i, l in enumerate(left[4]) if l)
            spill = sum(xs[i]*e for i, e in enumerate(right[4]) if e)
            assert main + offset + high + low + spill == expected, (t, g, len(xs))
            dots += 1
    return singles, dots


def check_widths(k, peak):
    """Sufficient absolute-sum bounds for these formulas and this maximum K."""
    assert k * 128**2 < 2**31
    for bits in (7, 8):
        r = 1 << bits
        shift = 19 - 2*bits
        coeff = r*r + (r//2 - 1)*(r//2 + 1)
        main = coeff * k * (r//2)**2 * (1 << (2*shift))
        assert main + 2*k*peak**2 < 2**53
    main = 8*64*(4080 + 3824 + 60945) * k * 128**2
    # Bias, high or low activation spill, and full activation times weight spill.
    assert main + (8*8 + peak + 511)*k*peak < 2**63


def main():
    if not __debug__:
        raise SystemExit("Run without -O or PYTHONOPTIMIZE so all checks are active.")
    values = alphabet()
    check_widths(8960, max(values))
    cases = [(x, w, dot(x, w)) for x, w in vectors(values)]
    assert all(0 < len(x) <= 8960 and abs(s) < 2**63 for x, w, s in cases)
    results = []
    for bits in (7, 8):
        results.append((f"v13 signed {bits}-bit", (20 - 2*bits)**2,
                        verify_symmetric(values, cases, bits)))
    for t in (1, 2, 4, 8):
        name = "v15 / v16" if t == 1 else "v16"
        results.append((f"{name} t={t}", 4, verify_lists(values, cases, t)))
    for label, configs, (scalar, vector) in results:
        assert scalar == configs*254**2 and vector == configs*len(cases)
        print(f"{label:20s} {scalar:9d} scalar checks   {vector:4d} dot products")
    print(f"PASS: {sum(s for _,_,(s,v) in results)} scalars, "
          f"{sum(v for _,_,(s,v) in results)} dots, {len(cases)} vector pairs")


if __name__ == "__main__":
    main()
