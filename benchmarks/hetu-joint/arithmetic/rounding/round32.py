"""Exact finite E4M3FN dot products with one ties-to-even binary32 rounding.

All output words are Python integers containing the 32 interchange bits.
No host floating-point operations are performed.
"""

from operator import index
from typing import Iterable


def units512(raw: int) -> int:
    """Decode a finite E4M3FN byte as an integer in units of 2**-9."""
    raw = index(raw)
    if not 0 <= raw <= 255:
        raise ValueError("expected an unsigned byte")
    e, m = divmod(raw & 127, 8)
    if (e, m) == (15, 7):
        raise ValueError("E4M3FN NaN is outside the finite input domain")
    h = m if e == 0 else (8 + m) << (e - 1)
    return -h if raw & 128 else h


def dot_units(x: Iterable[int], y: Iterable[int]) -> int:
    """Return the exact integer dot product S, with no exponent applied."""
    return sum(units512(a) * units512(b) for a, b in zip(x, y, strict=True))


def round_binary32(n: int, power: int) -> int:
    """Return RN-even(n * 2**power) as a binary32 word, with gradual underflow."""
    n, power = index(n), index(power)
    if n == 0:
        return 0  # Exact cancellation and both source zeros canonicalize to +0.
    sign = 0x80000000 if n < 0 else 0
    magnitude = abs(n)
    top = magnitude.bit_length() - 1 + power
    if top < -150:
        return sign  # Strictly below half the smallest positive subnormal.
    if top > 127:
        return sign | 0x7F800000

    # Select the spacing of the destination before doing any rounding.
    exponent = max(top, -126)
    drop = exponent - 23 - power
    if drop <= 0:
        significand = magnitude << -drop
    else:
        significand, remainder = divmod(magnitude, 1 << drop)
        half = 1 << (drop - 1)
        if remainder > half or (remainder == half and significand & 1):
            significand += 1

    # Adding the hidden bit to exponent+126 supplies the bias of 127.
    # Addition also carries across the subnormal, binade and infinity edges.
    return sign | (((exponent + 126) << 23) + significand)


def scaled_dot_bits(total: int, r: int = 0, s: int = 0) -> int:
    """Round an already reconstructed S, using row and column scale exponents."""
    return round_binary32(total, index(r) + index(s) - 18)


def dot_bits(x: Iterable[int], y: Iterable[int], r: int = 0, s: int = 0) -> int:
    """Return binary32 bits for 2**(r+s) times an exact finite E4M3FN dot."""
    return scaled_dot_bits(dot_units(x, y), r, s)
