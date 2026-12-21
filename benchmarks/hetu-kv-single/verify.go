package main

import (
	"fmt"
	"github.com/consensys/gnark-crypto/ecc"
	"github.com/consensys/gnark/backend/groth16"
	"github.com/consensys/gnark/backend/witness"
	"io"
	"os"
)

func verifySaved() {
	p := groth16.NewProof(ecc.BN254)
	vk := groth16.NewVerifyingKey(ecc.BN254)
	pub, e := witness.New(ecc.BN254.ScalarField())
	must(e)
	for name, r := range map[string]io.ReaderFrom{"proof": p, "vk": vk, "public": pub} {
		f, e := os.Open(name + ".bin")
		must(e)
		_, e = r.ReadFrom(f)
		must(e)
		if _, e = f.Read(make([]byte, 1)); e != io.EOF {
			panic("trailing bytes")
		}
		must(f.Close())
	}
	must(groth16.Verify(p, vk, pub))
	fmt.Println("verified registered-segment component only")
}
