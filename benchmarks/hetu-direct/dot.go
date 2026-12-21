// Offline experiment only. The verifier must obtain trusted commitments independently.
package main

import (
	"crypto/rand"
	"github.com/consensys/gnark-crypto/ecc/bn254/fr"
	native "github.com/consensys/gnark-crypto/ecc/bn254/fr/poseidon2"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/std/hash/poseidon2"
	"math/big"
)

type V = frontend.Variable

const width = 4096

func secret() *big.Int {
	n, err := rand.Int(rand.Reader, new(big.Int).Lsh(big.NewInt(1), 192))
	must(err)
	return n
}
func digest(xs ...V) *big.Int {
	h := native.NewMerkleDamgardHasher()
	for _, v := range xs {
		var f fr.Element
		_, err := f.SetInterface(v)
		must(err)
		b := f.Bytes()
		_, err = h.Write(b[:])
		must(err)
	}
	return new(big.Int).SetBytes(h.Sum(nil))
}
func inCircuit(api frontend.API, xs ...V) V {
	h, err := poseidon2.New(api)
	must(err)
	h.Write(xs...)
	return h.Sum()
}

// 31 bytes < field capacity. Fixed input lengths per domain.
func pack(api frontend.API, x []V, bits, n int) []V {
	var out []V
	for i := 0; i < len(x); i += n {
		var p V = 0
		for j := min(i+n, len(x)) - 1; j >= i; j-- {
			p = api.Add(api.Mul(p, 1<<bits), x[j])
		}
		out = append(out, p)
	}
	return out
}
func nativePack(x []int, bits, n int) []V {
	var out []V
	for i := 0; i < len(x); i += n {
		p := new(big.Int)
		for j := min(i+n, len(x)) - 1; j >= i; j-- {
			if x[j] < 0 || x[j] >= 1<<bits {
				panic("out of range")
			}
			p.Lsh(p, uint(bits))
			p.Add(p, big.NewInt(int64(x[j])))
		}
		out = append(out, p)
	}
	return out
}

type Batch struct {
	Epoch    int
	Answers  [25][64]int
	Expected [25][2][]int
	Mask     int
}
