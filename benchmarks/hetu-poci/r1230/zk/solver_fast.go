//go:build fastsolve

package main

import (
	"crypto/sha256"
	"fmt"
	"math/big"
	"os"
	"slices"
	"time"

	"github.com/consensys/gnark-crypto/ecc/bn254/fr"
	"github.com/consensys/gnark/backend/groth16"
	"github.com/consensys/gnark/constraint"
	csbn "github.com/consensys/gnark/constraint/bn254"
	"github.com/consensys/gnark/constraint/solver"
	"github.com/consensys/gnark/frontend"
	fcs "github.com/consensys/gnark/frontend/cs"
)

func prepare(cs constraint.ConstraintSystem) { csbn.Prepare(cs.(*csbn.R1CS)) }

// 新旧两种调度对同一份输入求解: 全部变量和 A/B/C 必须逐个相同; 改坏输入后两者都必须报错
func compareSolvers(name, dir string) {
	cs := groth16.NewCS(curve)
	restore(name+".r1cs", cs)
	t0 := time.Now()
	steps := csbn.Prepare(cs.(*csbn.R1CS))
	fmt.Println(name, "plan_s", time.Since(t0).Seconds(), "steps", steps, "levels", len(cs.(*csbn.R1CS).Levels))
	mt := modelTree()
	dataDir = dir
	tt := traceTree()
	opt := solver.OverrideHint(solver.GetHintID(fcs.Bsb22CommitmentComputePlaceholder), func(_ *big.Int, in, out []*big.Int) error {
		h := sha256.New()
		for _, x := range in {
			h.Write(x.Bytes())
			h.Write([]byte{0xff})
		}
		out[0].Mod(new(big.Int).SetBytes(h.Sum(nil)), field)
		return nil
	})
	opts := []solver.Option{opt}
	for id, n := range cs.(*csbn.R1CS).MHintsDependencies { // 承诺的盲化随机数: 比较时固定
		if n == "github.com/consensys/gnark/internal/hints.Randomize" {
			opts = append(opts, solver.OverrideHint(id, func(_ *big.Int, _, out []*big.Int) error {
				for i := range out {
					out[i].SetInt64(int64(7 + i))
				}
				return nil
			}))
		}
	}
	for i := range 2 {
		t0 = time.Now()
		c := witnessFor(name, draw(fmt.Sprint("solve", i)), mt, tt)
		w, e := frontend.NewWitness(c, field)
		must(e)
		fmt.Println(name, "witness_s", time.Since(t0).Seconds())
		run := func(mode string) (*csbn.R1CSSolution, error) {
			must(os.Setenv("HETU_SOLVER", mode))
			t0 := time.Now()
			r, e := cs.Solve(w, opts...)
			fmt.Println(name, "mode", mode, "solve_s", time.Since(t0).Seconds(), "err", e != nil)
			if e != nil {
				return nil, e
			}
			return r.(*csbn.R1CSSolution), nil
		}
		a, e := run("new")
		must(e)
		b, e := run("old")
		must(e)
		same := slices.Equal(a.W, b.W) && slices.Equal(a.A, b.A) && slices.Equal(a.B, b.B) && slices.Equal(a.C, b.C)
		fmt.Println(name, "wires", len(a.W), "same", same)
		if !same {
			os.Exit(1)
		}
		if i == 0 { // 改掉最后一个私有输入和中间一个私有输入
			v := w.Vector().(fr.Vector)
			for _, k := range []int{len(v) - 1, len(v) / 2} {
				old := v[k]
				v[k].SetUint64(12345678901)
				_, e1 := run("new")
				_, e2 := run("old")
				v[k] = old
				fmt.Println(name, "tampered", k, "rejected new", e1 != nil, "old", e2 != nil)
				if e1 == nil || e2 == nil {
					os.Exit(1)
				}
			}
		}
	}
}
