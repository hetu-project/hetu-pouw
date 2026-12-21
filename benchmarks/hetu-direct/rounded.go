package main

import (
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/std/lookup/logderivlookup"
	"github.com/consensys/gnark/std/rangecheck"
	"math/bits"
)

// All unscaled values have unit 2^-18. Four E4M3 groups per FP32 merge.
const steps = 160

type scalar struct{ mantissa, exponent V }

func pow2(api frontend.API, n V, width int) V {
	var y V = 1
	for i, b := range api.ToBinary(n, width) {
		y = api.Mul(y, api.Add(1, api.Mul(b, (1<<(1<<i))-1)))
	}
	return y
}
func signed(api frontend.API, v, negative V) V {
	api.AssertIsBoolean(negative)
	return api.Mul(v, api.Sub(1, api.Mul(2, negative)))
}

// Bounded quotient and scaled remainder, plus a canonical shift.
// For promotion the lower tail is 2*rem - guard*2^shift. Its nonzero bit
// is the sticky bit, including at an exact midpoint.
func splitMag(api frontend.API, mag V, precision int) (V, V) {
	rc := rangecheck.New(api)
	a, err := api.Compiler().NewHint(splitHint, 4, mag, precision)
	must(err)
	shift, q, lsb, guard := a[0], a[1], a[2], a[3]
	scale := pow2(api, shift, 5)
	api.AssertIsBoolean(lsb)
	api.AssertIsBoolean(guard)
	rc.Check(api.Mul(api.Sub(q, lsb), api.Inverse(2)), precision-1)
	// Positive shift requires a normalized leading bit.
	rc.Check(api.Sub(q, api.Mul(api.Sub(1, api.IsZero(shift)), 1<<(precision-1))), precision)
	// tail / 2^shift lies in [0,1). Multiplication by 2^31 is exact.
	rest := api.Sub(mag, api.Mul(q, scale))
	tail := api.Sub(api.Mul(2, rest), api.Mul(guard, scale))
	rc.Check(api.Mul(tail, api.Div(1<<31, scale)), 31)
	trunc := api.Mul(q, scale)
	if precision == 14 {
		return trunc, 0
	}
	up := api.And(guard, api.Or(lsb, api.Sub(1, api.IsZero(tail))))
	return trunc, api.Mul(up, scale)
}
func promoted(api frontend.API, raw, negative V) V {
	v := signed(api, raw, negative)
	q, inc := splitMag(api, v, 24)
	return signed(api, api.Add(q, inc), negative)
}
func directDot(api frontend.API, x, w []scalar, aligned logderivlookup.Table) (V, V) {
	rc := rangecheck.New(api)
	var acc, cmag, cneg, sign V = 0, 0, 0, 0
	for i := 0; i < 128; i++ {
		var powers [33]V
		powers[0] = cmag
		for j := 0; j < 32; j++ {
			powers[j+1] = api.Add(16, x[i*32+j].exponent, w[i*32+j].exponent)
		}
		vars, err := api.Compiler().NewHint(alignHint, 3, powers[:]...)
		must(err)
		shift, carryQ, maxHits := vars[0], vars[1], vars[2]
		g := pow2(api, shift, 5)
		scale := api.Div(1<<31, g)
		rem := func(v, q V) { rc.Check(api.Mul(api.Sub(v, api.Mul(q, g)), scale), 31) }
		top := api.ToBinary(carryQ, 14)[13]
		rem(cmag, carryQ)
		// The low part is a signed aligned term. Each term attaining
		// the top exponent adds 2^22. There are at most 32 such terms.
		// |sum| <= 32*225*128+16383 < 2^20, so the high count is
		// unique even with the 21-bit signed magnitude checked below.
		api.ToBinary(maxHits, 6)
		api.AssertIsDifferent(api.Add(top, api.IsZero(shift), maxHits), 0)
		var keys [32]V
		for j := range keys {
			u, v := x[32*i+j], w[32*i+j]

			gap := api.Sub(api.Add(shift, 7), u.exponent, v.exponent)
			// Nonnegative gap iff the linear index can be valid.
			keys[j] = api.Add(api.Mul(961, gap), api.Mul(31, u.mantissa), v.mantissa, 480)
		}
		vals := aligned.Lookup(keys[:]...)
		sum := api.Add(signed(api, carryQ, cneg), api.Mul(-(1<<22), maxHits), vals...)
		neg := signOf(api, sum)
		mag := signed(api, sum, neg)
		rc.Check(mag, 21)
		trunc, _ := splitMag(api, mag, 14)
		cmag = api.Mul(trunc, g)
		cneg = neg
		if i%4 == 3 {
			val := api.Add(acc, signed(api, cmag, cneg))
			sign = signOf(api, val)
			acc = promoted(api, val, sign)
			cmag, cneg = 0, 0
		}
	}
	return acc, sign
}
func abs(x int) int {
	if x < 0 {
		return -x
	}
	return x
}
func negative(x int) int {
	if x < 0 {
		return 1
	}
	return 0
}
func signedInt(x, sign int) int { return (1 - 2*sign) * x }
func readByte(x int) (int, int) {
	if x < 0 || x > 255 || x&127 == 127 {
		panic("invalid fp8")
	}
	e, m := (x&127)>>3, x&7
	if e == 0 {
		return signedInt(m, x>>7), 0
	}
	return signedInt((m+8)<<(e-1), x>>7), e - 1
}
func nearest(v int) int {
	m := abs(v)
	k := bits.Len(uint(m)) - 24
	if k <= 0 {
		return v
	}
	r, q := m&((1<<k)-1), m>>k
	if r > 1<<(k-1) || r == 1<<(k-1) && q&1 == 1 {
		q++
	}
	return signedInt(q<<k, negative(v))
}
