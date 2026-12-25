package main

import (
	"bufio"
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"github.com/consensys/gnark-crypto/ecc"
	"github.com/consensys/gnark/backend/groth16"
	"github.com/consensys/gnark/backend/witness"
	"github.com/consensys/gnark/constraint"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/r1cs"
	rec "github.com/consensys/gnark/std/recursion/groth16"
	"io"
	"os"
	"time"
)

var curve = ecc.BN254
var field = curve.ScalarField()

func must(e error) {
	if e != nil {
		panic(e)
	}
}
func load(s string) []byte { b, e := os.ReadFile(s); must(e); return b }
func dec(s string) []byte  { b, e := hex.DecodeString(s); must(e); return b }
func sha(b []byte) string  { return fmt.Sprintf("%x", sha256.Sum256(b)) }
func save(s string, x io.WriterTo) {
	f, err := os.OpenFile(s+".part", os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0600)
	must(err)
	_, err = x.WriteTo(f)
	must(err)
	must(f.Close())
	must(os.Rename(s+".part", s))
}
func restore(s string, x io.ReaderFrom) {
	f, err := os.Open(s)
	must(err)
	_, err = x.ReadFrom(f)
	must(err)
	b := make([]byte, 1)
	n, err := f.Read(b)
	if n != 0 || err != io.EOF {
		panic("trailing bytes")
	}
	must(f.Close())
}
func getVK(name string) groth16.VerifyingKey {
	v := groth16.NewVerifyingKey(curve)
	restore(name+".vk", v)
	return v
}
func verify(vk groth16.VerifyingKey, p groth16.Proof, w witness.Witness) error {
	return groth16.Verify(p, vk, w, rec.GetNativeVerifierOptions(field, field))
}
func setup(name string, shape frontend.Circuit) constraint.ConstraintSystem {
	then := time.Now()
	cs, err := frontend.Compile(field, r1cs.NewBuilder, shape, frontend.WithCapacity(5200000))
	must(err)
	fmt.Println(name, "compile", cs.GetNbConstraints(), "constraints", cs.GetNbInternalVariables(), "internal", time.Since(then))
	then = time.Now()
	key, v, err := groth16.Setup(cs)
	must(err)
	save(name+".vk", v)
	fmt.Println(name, "setup", time.Since(then), "vk", sha(load(name+".vk")))
	f, err := os.Create(name + ".pk.part")
	must(err)
	buf := bufio.NewWriterSize(f, 1<<22)
	_, err = key.WriteRawTo(buf)
	must(err)
	must(buf.Flush())
	must(err)
	must(f.Close())
	must(os.Rename(name+".pk.part", name+".pk"))
	save(name+".r1cs", cs)
	fmt.Println(name, "setup_with_io", time.Since(then))
	return cs
}
func getKey(name string) (constraint.ConstraintSystem, groth16.ProvingKey) {
	cs := groth16.NewCS(curve)
	restore(name+".r1cs", cs)
	key := groth16.NewProvingKey(curve)
	f, e := os.Open(name + ".pk")
	must(e)
	_, e = key.UnsafeReadFrom(bufio.NewReaderSize(f, 1<<22))
	must(e)
	must(f.Close())
	return cs, key
}
func proofPair(name string) (groth16.Proof, witness.Witness) {
	p := groth16.NewProof(curve)
	restore(name+".proof", p)
	w, e := witness.New(field)
	must(e)
	restore(name+".public", w)
	return p, w
}
func fields(w witness.Witness, n int) []byte {
	b, e := w.MarshalBinary()
	must(e)
	if len(b) != 12+n*32 || !bytes.Equal(b[4:8], []byte{0, 0, 0, 0}) {
		panic("unexpected public shape")
	}
	return b[12:]
}
