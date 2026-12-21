package main

import (
	"github.com/consensys/gnark/frontend"
)

// Normalize a nonnegative integer to 'precision' significant bits, ties to even.
// For nonzero x the rounded value is mantissa * 2^(top - precision + 1).
func normalize(api frontend.API, x V, n, precision int) (V, V) {
	bits := api.ToBinary(x, n)
	var seen, top, scale V = 0, 0, 0
	for i := n - 1; i >= 0; i-- {
		hit := api.Mul(bits[i], api.Sub(1, seen))
		seen = api.Add(seen, hit)
		top = api.Add(top, api.Mul(i, hit))
		scale = api.Add(scale, api.Mul(1<<(n-1-i), hit))
	}
	b := api.ToBinary(api.Mul(x, scale), n)
	cut := n - precision
	upper := api.FromBinary(b[cut:]...)
	var sticky V = 0
	for i := 0; i < cut-1; i++ {
		sticky = api.Or(sticky, b[i])
	}
	up := api.And(b[cut-1], api.Or(sticky, b[cut]))
	rounded := api.Add(upper, up)
	carry := api.IsZero(api.Sub(rounded, 1<<precision))
	return api.Select(carry, 1<<(precision-1), rounded), api.Add(top, carry)
}

type scaleWords struct{ mant, exponent V }

func positiveScale(api frontend.API, v V) scaleWords {
	// Positive normal FP32, exponent between -31 and 0. This restricted
	// profile guarantees no underflow or overflow at either multiplication.
	b := api.ToBinary(v, 31)
	field := api.FromBinary(b[23:]...)
	api.ToBinary(api.Sub(field, 96), 5)
	return scaleWords{api.Add(1<<23, api.FromBinary(b[:23]...)), api.Sub(field, 127)}
}
func writeback(api frontend.API, acc, neg V, a, b scaleWords) V {
	// acc is an integer in units 2^-18, rounded to 24 significant bits.
	mag := signed(api, acc, neg)
	zero := api.IsZero(mag)
	api.AssertIsEqual(api.Mul(zero, neg), 0)
	m, e := normalize(api, mag, 51, 24)
	e = api.Sub(e, 18)
	for _, s := range []scaleWords{a, b} {
		p, h := normalize(api, api.Mul(m, s.mant), 48, 24)
		m, e = p, api.Add(e, s.exponent, h, -46)
	}
	bm, bh := normalize(api, m, 24, 8)
	biased := api.Add(e, bh, 127-23)
	word := api.Add(api.Mul(neg, 1<<15), api.Mul(biased, 128), bm, -128)
	return api.Select(zero, 0, word)
}
