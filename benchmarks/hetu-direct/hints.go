package main

import (
	"github.com/consensys/gnark/constraint/solver"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/std/rangecheck"
	"math/big"
	"math/bits"
)

func init() { solver.RegisterHint(alignHint, signHint, logHint, splitHint) }

// The hints only supply candidates. The constraints check every result.
func alignHint(_ *big.Int, in, out []*big.Int) error {
	c := in[0].Uint64()
	top := bits.Len64(c) - 7
	for _, v := range in[1:] {
		top = max(top, int(v.Uint64())-16)
	}
	s := max(0, top-7)
	hits := 0
	for _, v := range in[1:] {
		if int(v.Uint64()) == s+7+16 {
			hits++
		}
	}
	out[0].SetUint64(uint64(s))
	out[1].SetUint64(c >> s)
	out[2].SetUint64(uint64(hits))
	return nil
}
func signHint(p *big.Int, in, out []*big.Int) error {
	out[0].SetInt64(0)
	if in[0].Cmp(new(big.Int).Rsh(p, 1)) > 0 {
		out[0].SetInt64(1)
	}
	return nil
}
func logHint(_ *big.Int, in, out []*big.Int) error {
	out[0].SetInt64(int64(max(in[0].BitLen()-1, 0)))
	return nil
}
func signOf(api frontend.API, x V) V {
	v, e := api.Compiler().NewHint(signHint, 1, x)
	must(e)
	return v[0]
}

// mag is the rounded integer before multiplication by 2^-18. A nonzero
// normal value has a unique 24-bit significand at the proven exponent.
func fpWord(api frontend.API, mag, neg V) V {
	zero := api.IsZero(mag)
	v, e := api.Compiler().NewHint(logHint, 1, mag)
	must(e)
	k := v[0]
	divisor := pow2(api, k, 6)
	mant := api.Div(api.Mul(mag, 1<<23), divisor)
	rangecheck.New(api).Check(api.Sub(mant, api.Mul(api.Sub(1, zero), 1<<23)), 23)
	api.AssertIsEqual(api.Mul(zero, api.Add(k, neg)), 0)
	return api.Select(zero, 0, api.Add(api.Mul(neg, 1<<31), api.Mul(api.Add(k, 108), 1<<23), mant))
}

func splitHint(_ *big.Int, in, out []*big.Int) error {
	v := in[0].Uint64()
	s := max(0, bits.Len64(v)-int(in[1].Uint64()))
	q := v >> s
	out[0].SetUint64(uint64(s))
	out[1].SetUint64(q)
	out[2].SetUint64(q & 1)
	out[3].SetUint64(0)
	if s > 0 {
		out[3].SetUint64((v >> (s - 1)) & 1)
	}
	return nil
}
