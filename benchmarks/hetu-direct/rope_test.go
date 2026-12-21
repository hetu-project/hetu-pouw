package main

import (
	"github.com/consensys/gnark-crypto/ecc"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/r1cs"
	"math"
	"testing"
)

type pairTest struct{ X, Y, A, B V }

func (p *pairTest) Define(api frontend.API) error {
	r := rotate(api, p.X, p.Y, [2]int64{int64(math.Float32bits(float32(math.Cos(999)))), int64(math.Float32bits(float32(math.Sin(999))))})
	api.AssertIsEqual(p.A, r[0])
	api.AssertIsEqual(p.B, r[1])
	return nil
}
func bf(x float32) uint16 {
	v := math.Float32bits(x)
	return uint16((v + 32767 + ((v >> 16) & 1)) >> 16)
}
func TestRotate(t *testing.T) {
	f := ecc.BN254.ScalarField()
	cc, e := frontend.Compile(f, r1cs.NewBuilder, &pairTest{})
	must(e)
	c, s := float32(math.Cos(999)), float32(math.Sin(999))
	for _, x := range []float32{0.125, -0.5, 0.015625, 3, -12, 0.000244140625} {
		y := float32(0.25)
		a, b := bf(float32(x*c)-float32(y*s)), bf(float32(y*c)+float32(x*s))
		w, e := frontend.NewWitness(&pairTest{bf(x), bf(y), a, b}, f)
		must(e)
		if e = cc.IsSolved(w); e != nil {
			t.Fatal(e)
		}
	}
}
