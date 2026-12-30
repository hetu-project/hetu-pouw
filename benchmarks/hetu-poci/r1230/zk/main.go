package main

import (
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"math/big"
	"os"
	"strconv"
	"sync"
	"sync/atomic"
	"time"

	"github.com/consensys/gnark/constraint"
	"github.com/consensys/gnark/constraint/solver"
	"github.com/consensys/gnark/frontend"
	fcs "github.com/consensys/gnark/frontend/cs"
	"github.com/consensys/gnark/frontend/cs/r1cs"
)

var siluF [65536]float64

func shape(n string) frontend.Circuit {
	if n == "mlp" {
		return shapeMLP()
	}
	switch n {
	case "atn":
		return shapeATN()
	case "in":
		return &IN{}
	case "gu":
		return shapeGU()
	case "dn":
		return shapeDN()
	case "bind":
		return shapeBIND()
	case "out":
		return shapeOUT()
	}
	return shapeATT()
}
func witnessFor(n string, d Draw, mt, tt Tree) frontend.Circuit {
	if n == "mlp" {
		return mlpWitness(d, readRows(d.L, d.T), mt, tt)
	}
	switch n {
	case "bind": // 第 0 次用真实中奖的两行, 其余为随机抽查的行
		t := honestTicket()
		rows := [NBR]int{t.Rows[0], t.Rows[1]}
		if !bindFirst.CompareAndSwap(false, true) {
			rows = [NBR]int{d.IT[0], d.IT[1]}
		}
		return bindWitness(t, t.Layer, rows, nil, mt, tt)
	case "gu":
		return guWitness(d, readRows(d.L, d.T), mt, tt)
	case "dn":
		return dnWitness(d, readRows(d.L, d.T), mt, tt)
	case "in":
		return inWitness(d, readSeq(), nil, endsRoot(), tt)
	case "out":
		return outWitness(d, readSeq(), readRows(31, d.OT), readLogits(d.OT), endsRoot(), tt)
	}
	if n == "atn" {
		return atnWitness(d, readRows(d.L, d.T), history(d.L, d.G), tt)
	}
	return attWitness(d, readRows(d.L-1, d.T), readRows(d.L, d.T), mt, tt)
}

var endsRoot = sync.OnceValue(endsTree)

var honestTicket = sync.OnceValue(func() *Ticket { return ticket("honest") })
var bindFirst atomic.Bool

func solve(cs constraint.ConstraintSystem, c frontend.Circuit) error {
	w, e := frontend.NewWitness(c, field)
	must(e)
	// 承诺挑战在真实 Groth16 里由证明者计算; 仅求解时用输入的哈希代替
	opt := solver.OverrideHint(solver.GetHintID(fcs.Bsb22CommitmentComputePlaceholder), func(_ *big.Int, in, out []*big.Int) error {
		h := sha256.New()
		for _, x := range in {
			h.Write(x.Bytes())
			h.Write([]byte{0xff})
		}
		out[0].Mod(new(big.Int).SetBytes(h.Sum(nil)), field)
		return nil
	})
	return cs.IsSolved(w, opt)
}
func main() {
	op, name := os.Args[1], os.Args[2]
	initTables()
	b := load(dataDir + "/silu.bin")
	for i := range siluF {
		siluF[i] = bfv(binary.LittleEndian.Uint16(b[2*i:]))
	}
	switch op {
	case "honest": // 只编译并用真实数据求解
		n, _ := strconv.Atoi(os.Args[3])
		then := time.Now()
		cs, e := frontend.Compile(field, r1cs.NewBuilder, shape(name), frontend.WithCapacity(3000000))
		must(e)
		fmt.Println(name, "constraints", cs.GetNbConstraints(), "compile_s", time.Since(then).Seconds())
		then = time.Now()
		mt := modelTree()
		fmt.Println("model_root", mt[MD][0].String(), "s", time.Since(then).Seconds())
		then = time.Now()
		tt := traceTree()
		fmt.Println("trace_root", tt[TD][0].String(), "s", time.Since(then).Seconds())
		for i := range n {
			d := draw(fmt.Sprint("honest", i))
			c := witnessFor(name, d, mt, tt)
			then = time.Now()
			fmt.Println("honest", i, "layer", d.L, "token", d.T, "err", solve(cs, c), "solve_s", time.Since(then).Seconds())
		}
	case "attack":
		n, _ := strconv.Atoi(os.Args[3])
		attackAll(name, n)
	case "prove":
		n, _ := strconv.Atoi(os.Args[3])
		proveAll(name, n)
	case "serve":
		serveAll(os.Args[2:])
	case "check":
		checkAll(os.Args[2:])
	case "trees":
		compareTrees(os.Args[2:])
	case "solvers":
		compareSolvers(os.Args[2], os.Args[3])
	case "finger":
		fingerprints()
	case "same":
		sameCircuit(name)
	case "setup":
		setup(name, shape(name))
	}
}
