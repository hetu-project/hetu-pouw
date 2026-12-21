package main

import (
	"encoding/json"
	"github.com/consensys/gnark-crypto/ecc"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/r1cs"
	"os"
	"testing"
)

func TestFixture(t *testing.T) {
	b, e := os.ReadFile("data.json")
	if os.IsNotExist(e) {
		t.Skip("optional private fixture")
	}
	must(e)
	must(json.Unmarshal(b, &data))
	f := ecc.BN254.ScalarField()
	cs, e := frontend.Compile(f, r1cs.NewBuilder, &Direct{})
	must(e)
	t.Log(cs.GetNbConstraints())
	for _, a := range data.Cases {
		w, e := frontend.NewWitness(assignment(a), f)
		must(e)
		if e = cs.IsSolved(w); e != nil {
			t.Fatal(e)
		}
	}
}
