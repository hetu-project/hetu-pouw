package main

import (
	"fmt"
	"github.com/consensys/gnark-crypto/ecc"
	"github.com/consensys/gnark/backend/groth16"
	"github.com/consensys/gnark/backend/witness"
	"io"
	"os"
	"testing"
)

func TestSaved(t *testing.T) {
	read := func(name string, dst io.ReaderFrom) {
		f, e := os.Open(name + ".bin")
		must(e)
		defer f.Close()
		_, e = dst.ReadFrom(f)
		must(e)
		if _, e = f.Read(make([]byte, 1)); e != io.EOF {
			t.Fatal("unexpected trailing bytes")
		}
	}
	vk := groth16.NewVerifyingKey(ecc.BN254)
	read("vk", vk)
	for i := 0; i < 2; i++ {
		p := groth16.NewProof(ecc.BN254)
		pub, e := witness.New(ecc.BN254.ScalarField())
		must(e)
		read(fmt.Sprintf("proof%d", i), p)
		read(fmt.Sprintf("public%d", i), pub)
		must(groth16.Verify(p, vk, pub))
	}
}
