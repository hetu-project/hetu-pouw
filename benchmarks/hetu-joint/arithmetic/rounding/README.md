# One final binary32 rounding for finite E4M3FN dot products

This is a scalar CPU reference for the numerical target in *Exact E4M3FN Dot Products with Bounded Integer Multipliers*, sections “The source alphabet”, “Arithmetic and overflow” and “Rounding is part of the specification”. For signed integer row and column exponents `r,s` and equal-length sequences of raw finite E4M3FN bytes, it returns the 32 bits of

```text
RN-even(S × 2^(r+s−18)),    S = Σ h(xᵢ)h(yᵢ),    h(x) = 512x.
```

The scales must factor out of the sum. The caller supplies already quantized bytes or an exact signed integer S. The reference uses arbitrary-precision integer arithmetic, gradual underflow and overflow to signed infinity. It identifies the two source zeros, maps an exact zero sum to +0, and preserves the sign when a nonzero value rounds to zero. It rejects NaN bytes 7f and ff, out-of-range byte values and length mismatches. No floating-point exception flags are modeled.

## Run and reuse

Run in this directory with Python 3.10 or later and the standard library.

```sh
python3 -B verify.py
```

```python
from round32 import dot_bits, scaled_dot_bits, round_binary32

x, y = bytes.fromhex("58 01"), bytes.fromhex("50 05")
assert dot_bits(x, y, r=-67, s=-67) == 0x00400001
assert scaled_dot_bits(33554437, -67, -67) == 0x00400001
assert round_binary32(33554437, -152) == 0x00400001
```

Use `scaled_dot_bits` after exact integer reconstruction. Use `round_binary32(n, power)` for a general dyadic value with its full exponent already supplied. The returned value is an unsigned integer word independent of byte order.

## Why one rounding suffices

For nonzero S, put p = r+s−18 and t = floor(log₂|S|)+p, determined by integer bit length. If t < −150, the magnitude is strictly below half a minimum subnormal. If t > 127, the magnitude exceeds the overflow threshold. In the remaining cases put e = max(t, −126). Adjacent destination values bracketing the exact magnitude have spacing 2^(e−23), including at subnormal magnitudes. At the top of the range extend the finite lattice by one virtual neighbor at 2^128.

Divide |S| × 2^p by that spacing. A left shift gives an exact integer, or a right shift gives a quotient and remainder. Increment the quotient only above half a spacing or at a tie with an odd quotient. If the resulting integer is m, the positive output word is (e+126) × 2^23 + m. The hidden bit supplies the remaining bias for normal results. An integer carry automatically promotes the largest subnormal to the first normal, crosses a power of two, or produces infinity at the overflow midpoint (2^25−1) × 2^103. The sign is applied last.

## Two distinct ways to lose a bit

1. **Early binary32 conversion can fail at length two.** The byte pairs (58,50) and (01,05) give S = 2^25+5. With r=s=−67 the exact output in units of 2^−149 is S/8 = 4194304.625. It rounds to word 00400001. First rounding S to binary32 gives 2^25+4, yielding a tie that rounds to 00400000. Replacing 05 by 0b reverses the error. A single E4M3FN product has at most eight significant bits, so an unscaled integer product is exactly representable in binary32 at length one.

2. **The universal exact length for binary64 integer accumulation is 171197.** Put M = 229376. Every partial sum of at most 171197 terms has magnitude at most 171197 M² < 2^54, so every even partial sum is exactly representable. An odd partial sum contains an odd product. The largest odd magnitude of h is 15, so the odd partial sum is bounded by 171196 M² + 225 < 2^53. Products and all partial sums therefore fit binary64 exactly, in any addition tree.

   At length 171198, take 171196 copies of (7e,7e), then (70,71) and (01,01). The sum is 2^53+2^29+1. With r=s=0, its binary64 conversion loses the last unit and lands exactly on a binary32 midpoint after scaling. The direct word is 51000001 and the staged word is 51000000. Appending zeros extends the counterexample to every larger length. This bound concerns direct integer dot products, with exact power-of-two scaling wherever final binary32 rounding is sensitive. It does not bound intermediate values of a separate reconstruction algorithm. The paper's 8960-term reference lies within the safe range.

The cancellation example in the paper is a third, separate issue. Sequential binary32 addition of 2^16, 2^−8, −2^16 returns zero. The exact result rounded once is 3b800000 for every permutation.

## Reproducible checks

`vectors.json` gives 12 end-to-end dot products and 16 standalone dyadics. Each run encodes [repeat count, x byte in hex, y byte in hex]. Decimal strings preserve large integers in JSON readers. All output words use eight hexadecimal digits. Fields beginning with `via_` and `sequential_f32` record deliberately staged comparisons.

`verify.py` independently binary-searches positive binary32 words using exact integer distances measured in units of 2^−149. It checks every finite E4M3FN byte pair (64,516), 9,180 signed midpoint and adjacent cases across all 255 finite exponent fields, and 12,000 seeded dyadics with up to 512 input bits. It also checks the named vectors, input errors, extreme exponents and all six permutations of the cancellation example. Host floating point is used only to replay the staged comparisons. The midpoint and random checks sample the domain. The integer argument above covers arbitrary input lengths.
