// Component only: membership in a registered set of public first-layer traces.
package main

import (
	"bytes"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"github.com/consensys/gnark-crypto/ecc"
	"github.com/consensys/gnark-crypto/ecc/bn254/fr"
	native "github.com/consensys/gnark-crypto/ecc/bn254/fr/poseidon2"
	"github.com/consensys/gnark/backend/groth16"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/r1cs"
	poseidon "github.com/consensys/gnark/std/permutation/poseidon2"
	"io"
	"math/big"
	"os"
	"time"
)

type V = frontend.Variable

const N = 998

var registry [50][N]*big.Int

type Segment struct {
	Request, Root       V `gnark:",public"`
	Index, Blind, Nonce V
	Rows                [N]V
	Reads               [69][N]V
}

func (c *Segment) Define(api frontend.API) error {
	p, err := poseidon.NewPoseidon2(api)
	if err != nil {
		return err
	}
	var flags [50]V
	var count V = 0
	for j := range flags {
		flags[j] = api.IsZero(api.Sub(c.Index, j))
		count = api.Add(count, flags[j])
	}
	api.AssertIsEqual(count, 1)
	api.AssertIsEqual(c.Request, p.Compress(c.Blind, c.Index))
	root := p.Compress(c.Nonce, c.Request)
	for i, v := range c.Rows {
		var expected V = 0
		for j, f := range flags {
			expected = api.Add(expected, api.Mul(f, registry[j][i]))
		}
		api.AssertIsEqual(v, expected)
		for j := range c.Reads {
			api.AssertIsEqual(c.Reads[j][i], v)
		}
		root = p.Compress(root, v)
	}
	api.AssertIsEqual(root, c.Root)
	return nil
}
func must(e error) {
	if e != nil {
		panic(e)
	}
}
func read(name string, out any) { b, e := os.ReadFile(name); must(e); must(json.Unmarshal(b, out)) }
func value(s string) *big.Int {
	b, e := hex.DecodeString(s)
	must(e)
	if len(b) != 32 {
		panic("digest")
	}
	var z fr.Element
	z.SetBytes(b)
	return z.BigInt(new(big.Int))
}
func main() {
	if len(os.Args) == 2 && os.Args[1] == "verify" {
		verifySaved()
		return
	}
	var table [][]string
	read("table.json", &table)
	if len(table) != 50 {
		panic("registry")
	}
	for j, row := range table {
		if len(row) != N {
			panic("length")
		}
		for i, d := range row {
			registry[j][i] = value(d)
		}
	}
	cc, e := frontend.Compile(ecc.BN254.ScalarField(), r1cs.NewBuilder, &Segment{})
	must(e)
	pk, vk, e := groth16.Setup(cc)
	must(e)
	var reads [][]string
	read("reads.json", &reads)
	if len(reads) != 69 {
		panic("reads")
	}
	live := reads[0]
	h := native.NewCompressor(native.NewDefaultPermutation())
	hash := func(a, b V) V {
		var x, y, z fr.Element
		_, e := x.SetInterface(a)
		must(e)
		_, e = y.SetInterface(b)
		must(e)
		h.CompressField(&z, &x, &y)
		return z.BigInt(new(big.Int))
	}
	random := func() V { var z fr.Element; _, e := z.SetRandom(); must(e); return z.BigInt(new(big.Int)) }
	w := Segment{Index: 4, Blind: random(), Nonce: random()}
	for j, row := range reads {
		if len(row) != N {
			panic("rows")
		}
		for i, s := range row {
			w.Reads[j][i] = value(s)
		}
	}
	w.Request = hash(w.Blind, w.Index)
	w.Root = hash(w.Nonce, w.Request)
	for i, s := range live {
		w.Rows[i] = value(s)
		w.Root = hash(w.Root, w.Rows[i])
	}
	witness, e := frontend.NewWitness(&w, ecc.BN254.ScalarField())
	must(e)
	pub, e := witness.Public()
	must(e)
	start := time.Now()
	proof, e := groth16.Prove(cc, pk, witness)
	must(e)
	dt := time.Since(start)
	start = time.Now()
	must(groth16.Verify(proof, vk, pub))
	verify := time.Since(start)
	for name, obj := range map[string]interface {
		WriteTo(io.Writer) (int64, error)
	}{"proof": proof, "vk": vk, "public": pub} {
		var b bytes.Buffer
		_, e := obj.WriteTo(&b)
		must(e)
		must(os.WriteFile(name+".bin", b.Bytes(), 0600))
	}
	fmt.Printf("rows=%d constraints=%d prove=%v verify=%v\n", N, cc.GetNbConstraints(), dt, verify)
}
