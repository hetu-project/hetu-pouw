package main

import (
	"github.com/consensys/gnark-crypto/ecc"
	"github.com/consensys/gnark/backend/groth16"
	"github.com/consensys/gnark/backend/witness"
	"io"
	"os"
	"testing"
)

func TestSavedComponent(t *testing.T) {
	p := groth16.NewProof(ecc.BN254)
	vk := groth16.NewVerifyingKey(ecc.BN254)
	pub, e := witness.New(ecc.BN254.ScalarField())
	if e != nil {
		t.Fatal(e)
	}
	for name, r := range map[string]io.ReaderFrom{"proof": p, "vk": vk, "public": pub} {
		f, e := os.Open(name + ".bin")
		if e != nil {
			t.Fatal(e)
		}
		_, e = r.ReadFrom(f)
		f.Close()
		if e != nil {
			t.Fatal(e)
		}
	}
	if e = groth16.Verify(p, vk, pub); e != nil {
		t.Fatal(e)
	}
}
