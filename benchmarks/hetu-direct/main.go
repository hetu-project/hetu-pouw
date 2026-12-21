package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"github.com/consensys/gnark-crypto/ecc"
	"github.com/consensys/gnark/backend/groth16"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/r1cs"
	"io"
	"os"
	"time"
)

func must(e error) {
	if e != nil {
		panic(e)
	}
}

type Input struct {
	R  [2][2]int
	X  [2][width]int
	SX [2]int
	Y  [2][3]int
}

var data struct {
	CS    [2][2]int64
	W     [3][width]int
	SW    [3]int
	Cases [2]Input
}

type Direct struct {
	R    [2][2]V
	Root V `gnark:",public"`
	X    [2][width]V
	SX   [2]V
	Y    [2][3]V
	Salt V
}

func (c *Direct) Define(api frontend.API) error {
	parse, align := tables(api)
	var w [3][width]scalar
	for j, digits := range data.W {
		for i, d := range digits {
			v, e := readByte(d)
			m := v >> e
			if m == 0 {
				e = -8
			}
			w[j][i] = scalar{m, e}
		}
	}
	msg := []V{1001, c.Salt}
	for i := range c.X {
		x := parse(c.X[i][:])
		s := positiveScale(api, c.SX[i])
		msg = append(msg, c.SX[i])
		msg = append(msg, pack(api, c.X[i][:], 8, 31)...)
		for j := range w {
			acc, neg := directDot(api, x, w[j][:], align)
			api.AssertIsEqual(writeback(api, acc, neg, positiveScale(api, data.SW[j]), s), c.Y[i][j])
			msg = append(msg, c.Y[i][j])
		}
		for j, r := range rotate(api, c.Y[i][0], c.Y[i][1], data.CS[i]) {
			api.AssertIsEqual(r, c.R[i][j])
			msg = append(msg, c.R[i][j])
		}
	}
	api.AssertIsEqual(c.Root, inCircuit(api, msg...))
	return nil
}
func assignment(a Input) *Direct {
	c := &Direct{Salt: secret()}
	msg := []V{1001, c.Salt}
	for i := range a.X {
		c.SX[i] = a.SX[i]
		msg = append(msg, c.SX[i])
		msg = append(msg, nativePack(a.X[i][:], 8, 31)...)
		for j, x := range a.X[i] {
			c.X[i][j] = x
		}
		for j, y := range a.Y[i] {
			c.Y[i][j] = y
			msg = append(msg, y)
		}
		for j, r := range a.R[i] {
			c.R[i][j] = r
			msg = append(msg, r)
		}
	}
	c.Root = digest(msg...)
	return c
}
func save(name string, v io.WriterTo) {
	var b bytes.Buffer
	_, e := v.WriteTo(&b)
	must(e)
	must(os.WriteFile(name, b.Bytes(), 0600))
}
func main() {
	b, e := os.ReadFile("data.json")
	must(e)
	must(json.Unmarshal(b, &data))
	curve := ecc.BN254.ScalarField()
	cs, e := frontend.Compile(curve, r1cs.NewBuilder, &Direct{})
	must(e)
	fmt.Println("constraints", cs.GetNbConstraints())
	pk, vk, e := groth16.Setup(cs)
	must(e)
	prove := makeProver(cs, pk)
	save("vk.bin", vk)
	for r := 0; r < repeats; r++ {
		for i, a := range data.Cases {
			start := time.Now()
			w, e := frontend.NewWitness(assignment(a), curve)
			must(e)
			pub, e := w.Public()
			must(e)
			mid := time.Now()
			p, e := prove(w)
			must(e)
			end := time.Now()
			must(groth16.Verify(p, vk, pub))
			done := time.Now()
			fmt.Printf("result %d %d %d %d %d\n", r, i, mid.Sub(start).Microseconds(), end.Sub(mid).Microseconds(), done.Sub(end).Microseconds())
			if r == repeats-1 {
				save(fmt.Sprintf("proof%d.bin", i), p)
				save(fmt.Sprintf("public%d.bin", i), pub)
			}
		}
	}
}
