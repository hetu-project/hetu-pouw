package main

import (
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/std/lookup/logderivlookup"
)

func tables(api frontend.API) (func([]V) []scalar, logderivlookup.Table) {
	mant := logderivlookup.New(api)
	exp := logderivlookup.New(api)
	// Index 255 is excluded by the lookup, index 127 maps to a sentinel.
	for i := 0; i < 255; i++ {
		e, m := (i&127)>>3, i&7
		if e > 0 {
			m += 8
		}
		if i == 127 {
			m = 16
		}
		mant.Insert(signedInt(m, i>>7))
		// Either signed zero gets exponent -8. A zero product then
		// always has a positive gap, even opposite exponent 14.
		power := max(0, e-1)
		if m == 0 {
			power = -8
		}
		exp.Insert(power)
	}
	aligned := logderivlookup.New(api)
	// K = ((gap*31)+(u+15))*31 + (v+15), |u|,|v| <= 15.
	// All products from all outputs use one committed lookup table.
	for d := 0; d <= 54; d++ {
		for a := -15; a <= 15; a++ {
			for b := -15; b <= 15; b++ {
				z := a * b
				v := signedInt((abs(z)<<7)>>d, negative(z))
				if d == 0 {
					v += 1 << 22
				}
				aligned.Insert(v)
			}
		}
	}
	return func(raw []V) []scalar {
		y := make([]scalar, len(raw))
		m, e := mant.Lookup(raw...), exp.Lookup(raw...)
		for k := range y {
			api.AssertIsDifferent(m[k], 16)
			y[k] = scalar{m[k], e[k]}
		}
		return y
	}, aligned
}
