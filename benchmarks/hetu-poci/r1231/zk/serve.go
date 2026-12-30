// 常驻进程, 一行一个 JSON。serve = 矿工出证; check = 验证者 (不读矿工的任何文件, 公开量全部由链上数据自行重算)
package main

import (
	"bufio"
	"bytes"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math/big"
	"os"
	"sync"
	"time"

	"github.com/consensys/gnark/backend/groth16"
	"github.com/consensys/gnark/backend/witness"
	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/r1cs"
)

type job struct {
	Op, Dir, Salt, Circuit, Draw, Proof, Trace, Order, Resp string
	Pre                                                     []int
	P                                                       int
	At                                                      *[2]int
	L, N                                                    int
	Kinds, Toks                                             []int
	Rows                                                    []rowOpen
	Leaves                                                  []leafOpen
	Key, Root                                               string
}
type rep map[string]any

func loop(f func(j job) rep) {
	in := bufio.NewReaderSize(os.Stdin, 1<<20)
	fmt.Println("@@{\"ready\":true}")
	for {
		s, err := in.ReadBytes('\n')
		if err != nil {
			return
		}
		func() {
			t0 := time.Now()
			r := rep{}
			defer func() {
				if e := recover(); e != nil {
					r = rep{"err": fmt.Sprint(e)}
				}
				r["ms"] = time.Since(t0).Milliseconds()
				b, _ := json.Marshal(r)
				fmt.Println("@@" + string(b))
			}()
			var j job
			must(json.Unmarshal(s, &j))
			r = f(j)
		}()
	}
}
func short(e error) string {
	s := e.Error()
	return s[:min(len(s), 80)]
}
func b32(e E) string { x := e.Bytes(); return hex.EncodeToString(x[:]) }

type prover struct {
	f  func(witness.Witness) (groth16.Proof, error)
	vk groth16.VerifyingKey
}

func serveAll(names []string) {
	pr, mu, wg := map[string]prover{}, sync.Mutex{}, sync.WaitGroup{}
	for _, n := range names {
		wg.Add(1)
		go func() {
			defer wg.Done()
			cs, pk := getKey(n)
			prepare(cs)
			mu.Lock()
			pr[n] = prover{makeProver(cs, pk), nil}
			mu.Unlock()
		}()
	}
	mt := modelTree()
	endsRoot()
	wg.Wait()
	var tt Tree
	loop(func(j job) rep {
		if j.Op == "open" {
			devRow.Clear()
			dataDir, saltSeed = j.Dir, seedOf(unhex(j.Salt))
			tt = traceTree()
			s := readSeq()
			return rep{"trace": b32(tt[TD][0]), "order": b32(s.order()), "resp": b32(s.resp())}
		}
		if j.Op == "rows" {
			o := []rowOpen{}
			for _, t := range j.Toks {
				o = append(o, openRow(tt, j.L, t, j.Kinds))
			}
			return rep{"rows": o}
		}
		one := func(n string) (r rep) {
			defer func() {
				if e := recover(); e != nil {
					r = rep{"err": fmt.Sprint(e)}
				}
			}()
			t0 := time.Now()
			w, e := frontend.NewWitness(witnessFor(n, j.draw(), mt, tt), field)
			must(e)
			p, e := pr[n].f(w)
			if e != nil {
				return rep{"err": short(e)}
			}
			var b bytes.Buffer
			_, e = p.WriteTo(&b)
			must(e)
			return rep{"proof": hex.EncodeToString(b.Bytes()), "ms": time.Since(t0).Milliseconds()}
		}
		if j.Op == "proveall" { // 全部电路同时求解, 显卡部分在证明器里排队
			out, wg := make([]rep, len(names)), sync.WaitGroup{}
			for i, n := range names {
				wg.Add(1)
				go func() { defer wg.Done(); out[i] = one(n) }()
			}
			wg.Wait()
			all := rep{}
			for i, n := range names {
				if e, ok := out[i]["err"]; ok {
					return rep{"err": n + ": " + fmt.Sprint(e)}
				}
				all[n] = out[i]
			}
			return rep{"proofs": all}
		}
		return one(j.Circuit)
	})
}

// 只算输入/回复指纹 (登记时用, 不需要中间结果)
func fingerprints() {
	loop(func(j job) rep {
		dataDir, saltSeed = j.Dir, seedOf(unhex(j.Salt))
		s := readSeq()
		return rep{"order": b32(s.order()), "resp": b32(s.resp())}
	})
}
func big32(s string) *big.Int {
	x := new(big.Int).SetBytes(unhex(s))
	if len(s) != 64 || x.Cmp(field) >= 0 {
		panic("bad field element")
	}
	return x
}
func publics(j job, model, ends E) []any {
	d, tr := j.draw(), func() any { return big32(j.Trace) }
	var o []any
	add := func(x ...any) { o = append(o, x...) }
	ints := func(x []int) {
		for _, v := range x {
			o = append(o, v)
		}
	}
	switch j.Circuit {
	case "mlp":
		add(model, tr(), d.L, d.T)
		ints(d.GI[:])
		ints(d.DJ[:])
	case "gu":
		c := drawA(d)
		add(model, tr(), d.L, d.T)
		ints(c.G[:NCh/2])
		ints(c.U[NCh/2:])
	case "dn":
		c := drawA(d)
		add(model, tr(), d.L, d.T)
		ints(c.D[:])
	case "att":
		add(model, tr(), d.L, d.T)
		for k := range d.QI {
			ints(d.QI[k][:])
		}
		ints(d.OJ[:])
	case "atn":
		add(tr(), d.L, d.T, d.G)
	case "in":
		add(tr(), ends, big32(j.Order), big32(j.Resp))
		ints(d.IT[:])
		if len(j.Pre) != NPre {
			panic("bad prefix")
		}
		ints(j.Pre)
	case "out":
		add(tr(), ends, d.OT, j.P)
		ints(d.C[:])
	default:
		panic("unknown circuit")
	}
	return o
}
func checkAll(names []string) {
	vk := map[string]groth16.VerifyingKey{}
	for _, n := range names {
		vk[n] = getVK(n)
	}
	mt, et := modelTree(), endsRoot()
	loop(func(j job) rep {
		if j.Op == "roots" {
			return rep{"model": b32(mt[MD][0]), "ends": b32(et[ED][0])}
		}
		if j.Op == "rows" || j.Op == "leaves" {
			for _, o := range j.Rows {
				if e := checkRow(o, j.L, j.Kinds, j.Trace); e != nil {
					return rep{"ok": false, "why": short(e)}
				}
			}
			for _, o := range j.Leaves {
				if e := checkLeaf(o, j.Key, j.Root, j.N); e != nil {
					return rep{"ok": false, "why": short(e)}
				}
			}
			return rep{"ok": len(j.Rows)+len(j.Leaves) > 0}
		}
		pub := publics(j, mt[MD][0], et[ED][0])
		w, e := witness.New(field)
		must(e)
		ch := make(chan any, len(pub))
		for _, x := range pub {
			ch <- x
		}
		close(ch)
		must(w.Fill(len(pub), 0, ch))
		p := groth16.NewProof(curve)
		_, e = p.ReadFrom(bytes.NewReader(unhex(j.Proof)))
		must(e)
		t0 := time.Now()
		if e := verify(vk[j.Circuit], p, w); e != nil {
			return rep{"ok": false, "why": short(e)}
		}
		return rep{"ok": true, "verify_us": time.Since(t0).Microseconds()}
	})
}

// 当前源码编译出的电路必须和密钥配套的那份逐字节相同
func sameCircuit(n string) {
	cs, e := frontend.Compile(field, r1cs.NewBuilder, shape(n), frontend.WithCapacity(5200000))
	must(e)
	var b bytes.Buffer
	_, e = cs.WriteTo(&b)
	must(e)
	fmt.Println("CIRCUIT", n, cs.GetNbConstraints(), "same", bytes.Equal(b.Bytes(), load(n+".r1cs")))
}
