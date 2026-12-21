//go:build !icicle

package main

import (
	"github.com/consensys/gnark/backend/groth16"
	"github.com/consensys/gnark/backend/witness"
	"github.com/consensys/gnark/constraint"
)

const backendName = "native CPU"
const repeats = 1

func makeProver(cs constraint.ConstraintSystem, pk groth16.ProvingKey) func(witness.Witness) (groth16.Proof, error) {
	return func(w witness.Witness) (groth16.Proof, error) { return groth16.Prove(cs, pk, w) }
}
