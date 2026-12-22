"""Reproduce all checks from this directory with python3 -B verify.py."""

import itertools
import json
import math
from pathlib import Path
import random
import struct

if __package__:
    from .round32 import dot_bits, dot_units, round_binary32, scaled_dot_bits, units512
else:
    from round32 import dot_bits, dot_units, round_binary32, scaled_dot_bits, units512


INF = 0x7F800000
SIGN = 0x80000000


def equal(actual, expected, case):
    if actual != expected:
        raise AssertionError(f"{case}: got {actual!r}, expected {expected!r}")


def lattice(word):
    """Number of 2**-149 units, extending the last binade to a virtual 2**128."""
    field, fraction = divmod(word, 1 << 23)
    if field == 0:
        return fraction
    return ((1 << 23) + fraction) << (field - 1)


def oracle(n, power):
    """Independent binary search over destination encodings, using exact distances."""
    sign = SIGN if n < 0 else 0
    num = abs(n) << max(0, power + 149)
    den = 1 << max(0, -power - 149)
    lo, hi = 0, INF
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if lattice(mid) * den <= num:
            lo = mid
        else:
            hi = mid
    gap_lo = num - lattice(lo) * den
    gap_hi = lattice(hi) * den - num
    if gap_lo < gap_hi or (gap_lo == gap_hi and lo % 2 == 0):
        return sign | lo
    return sign | hi


def alphabet_checks():
    # Construct the sequence in order, without extracting exponent/fraction bits.
    positive = list(range(16))
    for shift in range(1, 15):
        positive.extend(i << shift for i in range(8, 16))
    positive.pop()  # The top code is NaN.
    table = {i: v for i, v in enumerate(positive)}
    table.update({128 + i: -v for i, v in enumerate(positive)})
    equal(len(table), 254, "finite bytes")
    equal(len(set(table.values())), 253, "finite values")
    for b, h in table.items():
        equal(units512(b), h, b)
    for a, b in itertools.product(table, repeat=2):
        equal(dot_bits([a], [b]), oracle(table[a] * table[b], -18), (a, b))
    return len(table) ** 2


def midpoint_checks():
    count = 0
    # At the beginning, middle and end of every finite exponent field, test
    # either side of a midpoint and the tie itself, for both signs.
    for field in range(255):
        for frac in (0, 1, 0x3FFFFF, 0x400000, 0x7FFFFE, 0x7FFFFF):
            lower = (field << 23) + frac
            center = 2 * (lattice(lower) + lattice(lower + 1))
            for sign in (1, -1):
                for offset in (-1, 0, 1):
                    n = sign * (center + offset)
                    expected = oracle(n, -151)
                    upper = offset > 0 or (offset == 0 and lower % 2 == 1)
                    equal(expected, (SIGN if sign < 0 else 0) | (lower + upper), n)
                    equal(round_binary32(n, -151), expected, n)
                    count += 1
    return count


def random_checks():
    rng = random.Random(70832)
    count = 12000
    for _ in range(count):
        width = rng.randint(1, 512)
        n = rng.getrandbits(width) * rng.choice((-1, 1))
        power = rng.randint(-175, 155) - width + 1
        equal(round_binary32(n, power), oracle(n, power), (n, power))
    return count


def f32_bits(value):
    # Host floating point is only used for the deliberately staged comparisons.
    return struct.pack(">f", value).hex()


def f32(value):
    return struct.unpack(">f", struct.pack(">f", value))[0]


def vector_checks():
    cases = json.loads(Path(__file__).with_name("vectors.json").read_text())
    examples = {}
    for case in cases["dyadic"]:
        n, power = int(case["n"]), case["power"]
        expected = int(case["bits"], 16)
        equal(oracle(n, power), expected, case["name"])
        equal(round_binary32(n, power), expected, case["name"])
    for case in cases["dot"]:
        name = case["name"]
        x, y = (b"".join(bytes.fromhex(run[i]) * run[0] for run in case["runs"])
                for i in (1, 2))
        r, s = case["r"], case["s"]
        power = r + s - 18
        n = dot_units(x, y)
        equal(n, int(case["S"]), name)
        expected = int(case["bits"], 16)
        equal(oracle(n, power), expected, name)
        equal(dot_bits(x, y, r, s), expected, name)
        equal(scaled_dot_bits(n, r, s), expected, name)
        staged = {}
        if "sequential_f32" in case:
            acc = 0.0
            for a, b in zip(x, y, strict=True):
                acc = f32(acc + math.ldexp(units512(a) * units512(b), power))
            staged["sequential_f32"] = f32_bits(acc)
            for perm in itertools.permutations(range(len(x))):
                equal(dot_bits([x[i] for i in perm], [y[i] for i in perm], r, s),
                      expected, (name, perm))
        if "via_f32" in case:
            staged["via_f32"] = f32_bits(math.ldexp(f32(n), power))
        if "via_f64" in case:
            acc = 0.0
            for a, b in zip(x, y, strict=True):
                acc += units512(a) * units512(b)
            equal(acc, n - 1, name)
            equal(acc, float(n), name)
            staged["via_f64"] = f32_bits(math.ldexp(acc, power))
        for key, bits in staged.items():
            equal(bits, case[key], name)
            equal(bits != case["bits"], True, name)
            examples[name] = {"K": len(x), "direct": case["bits"], key: bits}
    return sum(map(len, cases.values())), examples


def domain_checks():
    for bad in (-1, 127, 255, 256):
        try:
            dot_bits([bad], [0])
        except ValueError:
            continue
        raise AssertionError(f"accepted invalid byte {bad}")
    for x, y in (([], [0]), ([0], [])):
        try:
            dot_bits(x, y)
        except ValueError:
            continue
        raise AssertionError("accepted unequal lengths")
    equal(dot_bits([], []), 0, "empty sum")
    equal(dot_bits([128], [126]), 0, "negative zero")
    huge = 10**30
    equal(round_binary32(-1, -huge), SIGN, "extreme underflow")
    equal(round_binary32(-1, huge), SIGN | INF, "extreme overflow")
    equal(scaled_dot_bits(1 << 18, huge, -huge), 0x3F800000, "canceling scales")


def f64_limit():
    magnitudes = [abs(units512(i)) for i in range(127)]
    m = max(magnitudes)
    odd = max(k for k in magnitudes if k % 2)
    limit = (2**53 - odd**2) // m**2 + 1
    equal((m, odd, limit), (229376, 15, 171197), "extrema and length")
    equal(limit * m**2 < 2**54, True, "even partial sums")
    equal((limit - 1) * m**2 + odd**2 < 2**53, True, "odd partial sums")
    equal((limit - 1) * m**2 + units512(0x70) * units512(0x71) + 1,
          2**53 + 2**29 + 1, "first failing length")
    return limit


if __name__ == "__main__":
    domain_checks()
    fixtures, examples = vector_checks()
    print(json.dumps({
        "finite_byte_pairs": alphabet_checks(),
        "signed_midpoint_cases": midpoint_checks(),
        "random_dyadics": random_checks(),
        "named_vectors": fixtures,
        "binary64_exact_integer_dot_max_universal_K": f64_limit(),
        "staged_counterexamples": examples,
        "status": "passed",
    }, indent=2))
