package main

import (
	"fmt"
	"math"
	"math/big"
	"math/rand"
	"os"
	"sync"
	"time"

	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/frontend/cs/r1cs"
)

func clone(r *Rows) *Rows {
	n := new(Rows)
	for k := range r {
		n[k] = append([]uint16(nil), r[k]...)
	}
	return n
}
func roll(x []uint16) []uint16 { return append(append([]uint16(nil), x[1:]...), x[0]) }

// 与真实行同尺度的随机数, 不运行模型
func fake(rg *rand.Rand, like []uint16) []uint16 {
	s := 0.
	for _, v := range like {
		s += bfv(v) * bfv(v)
	}
	s = math.Sqrt(s / float64(len(like)))
	x := make([]uint16, len(like))
	for i := range x {
		x[i] = tobf(rg.NormFloat64() * s)
	}
	return x
}
func add(a, b []uint16) []uint16 {
	x := make([]uint16, len(a))
	for i := range x {
		x[i] = tobf(bfv(a[i]) + bfv(b[i]))
	}
	return x
}

// 攻击者老实算出单个通道的正确值
func trueDot(l, k, ch int, z []V, s float64) uint16 {
	w, sw := weight(l, k, ch)
	t := 0
	for i, b := range w {
		if mode7 && (k == 4 || k == 5) {
			t += int(int8(z[i].(int))) * int(int8(b)) << 18
		} else {
			t += decode(z[i].(int)) * decode(int(b))
		}
	}
	f, _ := sw.Float64()
	return tobf(float64(t) / (512 * 512) * s * math.Ldexp(f, -GW))
}
func normOf(x []uint16, l, which int, mt Tree) ([]V, float64) {
	n := normWitness(x, l, which, mt)
	return n.Z, toF(n.Scale)
}
func pOf(g, u []uint16) ([]V, float64) {
	f := make([]float64, I)
	m := 0.
	for i := range f {
		f[i] = bfr(siluF[g[i]] * bfv(u[i]))
		m = math.Max(m, math.Abs(f[i]))
	}
	s := float64(float32(m) / 448)
	z := make([]V, I)
	for i, x := range f {
		z[i] = int(tofp8(float64(float32(x) / float32(s))))
	}
	return z, s
}
func yOf(y []uint16) ([]V, float64) {
	m := 0.
	for _, v := range y {
		m = math.Max(m, math.Abs(bfv(v)))
	}
	s := float64(float32(m) / 448)
	z := make([]V, H)
	for i, v := range y {
		z[i] = int(tofp8(float64(float32(bfv(v)) / float32(s))))
	}
	return z, s
}

func toF(x V) float64 {
	f, _ := new(big.Float).SetInt(x.(*big.Int)).Float64()
	return math.Ldexp(f, -GW)
}
func scaleBy(x V, a, b int64) V {
	y := new(big.Int).Mul(x.(*big.Int), big.NewInt(a))
	return y.Div(y, big.NewInt(b))
}

func firstKey(m map[string]int) string {
	for k := range m {
		return k
	}
	return ""
}

type attack struct {
	name string
	want string // reject: 必须拒绝; rate: 只统计比例; gap: 已知未覆盖
	run  func(d Draw, rg *rand.Rand) frontend.Circuit
}

func attackAll(name string, n int) {
	mt, tt := modelTree(), traceTree()
	mlp := func(f func(d Draw, r *Rows, rg *rand.Rand)) func(Draw, *rand.Rand) frontend.Circuit {
		return func(d Draw, rg *rand.Rand) frontend.Circuit {
			r := clone(readRows(d.L, d.T))
			f(d, r, rg)
			return mlpWitness(d, r, mt, tt)
		}
	}
	fixDown := func(d Draw, r *Rows) { // 由伪造的 g,u 正确推出被抽 Down 通道
		p, s := pOf(r[2], r[3])
		for _, c := range d.DJ {
			r[4][c] = trueDot(d.L, 6, c, p, s)
		}
		r[0] = add(r[1], r[4])
	}
	wrap := func(m *MLP, f func(m *MLP)) frontend.Circuit { f(m); return m }
	honest := func(d Draw) *MLP { return mlpWitness(d, readRows(d.L, d.T), mt, tt) }
	partial := func(frac float64) func(Draw, *rand.Rand) frontend.Circuit {
		return mlp(func(d Draw, r *Rows, rg *rand.Rand) {
			g, u := roll(r[2]), roll(r[3])
			for i := range g {
				if rg.Float64() < frac {
					r[2][i], r[3][i] = g[i], u[i]
				}
			}
			fixDown(d, r)
		})
	}
	list := []attack{
		{"诚实对照", "accept", func(d Draw, _ *rand.Rand) frontend.Circuit { return honest(d) }},
		{"整段随机编造(不跑模型)", "reject", mlp(func(d Draw, r *Rows, rg *rand.Rand) {
			for _, k := range []int{1, 2, 3, 4} {
				r[k] = fake(rg, r[k])
			}
			r[0] = add(r[1], r[4])
		})},
		{"旧攻击:编造后只算对各1个通道", "reject", mlp(func(d Draw, r *Rows, rg *rand.Rand) {
			for _, k := range []int{1, 2, 3, 4} {
				r[k] = fake(rg, r[k])
			}
			z, s := normOf(r[1], d.L, 1, mt)
			c := d.GI[0]
			r[2][c], r[3][c] = trueDot(d.L, 4, c, z, s), trueDot(d.L, 5, c, z, s)
			p, ps := pOf(r[2], r[3])
			r[4][d.DJ[0]] = trueDot(d.L, 6, d.DJ[0], p, ps)
			r[0] = add(r[1], r[4])
		})},
		{"跳过Gate/Up(真实值错位)", "reject", mlp(func(d Draw, r *Rows, _ *rand.Rand) { r[2], r[3] = roll(r[2]), roll(r[3]); fixDown(d, r) })},
		{"跳过Down(真实值错位)", "reject", mlp(func(d Draw, r *Rows, _ *rand.Rand) { r[4] = roll(r[4]); r[0] = add(r[1], r[4]) })},
		{"复用相邻token的MLP结果", "reject", mlp(func(d Draw, r *Rows, _ *rand.Rand) {
			o := readRows(d.L, (d.T+1)%T)
			r[2], r[3], r[4] = o[2], o[3], o[4]
			r[0] = add(r[1], r[4])
		})},
		{"残差输出改1个元素", "reject", mlp(func(d Draw, r *Rows, rg *rand.Rand) {
			i := rg.Intn(H)
			r[0][i] = r[0][i] + 3 // 3 个 BF16 末位
		})},
		{"对照:篡改mid但MLP全部照算(应由B段抓)", "gap", mlp(func(d Draw, r *Rows, rg *rand.Rand) {
			r[1] = fake(rg, r[1])
			z, s := normOf(r[1], d.L, 1, mt)
			for _, c := range d.GI {
				r[2][c], r[3][c] = trueDot(d.L, 4, c, z, s), trueDot(d.L, 5, c, z, s)
			}
			fixDown(d, r)
		})},
		{"激活行改1个码", "reject", func(d Draw, rg *rand.Rand) frontend.Circuit {
			return wrap(honest(d), func(m *MLP) { i := rg.Intn(I); m.P[i] = m.P[i].(int) ^ 2 })
		}},
		{"放大激活尺度2%", "reject", func(d Draw, _ *rand.Rand) frontend.Circuit {
			return wrap(honest(d), func(m *MLP) { m.PQ.S = scaleBy(m.PQ.S, 102, 100) })
		}},
		{"提交后换数据(根不变)", "reject", func(d Draw, rg *rand.Rand) frontend.Circuit {
			r := clone(readRows(d.L, d.T))
			i := rg.Intn(I)
			r[2][i] ^= 1
			m := mlpWitness(d, r, mt, tt)
			m.Trace = tt[TD][0]
			return m
		}},
		{"换用别的权重行", "reject", func(d Draw, _ *rand.Rand) frontend.Circuit {
			return wrap(honest(d), func(m *MLP) {
				w, s := weight(d.L, 4, (d.GI[0]+1)%I)
				m.Gate[0].W, m.Gate[0].Sw = vars(w), s
			})
		}},
		{"偷工10%的Gate/Up通道", "rate", partial(.1)},
		{"偷工30%的Gate/Up通道", "rate", partial(.3)},
	}
	if name == "att" {
		att := func(f func(d Draw, prev, r *Rows, rg *rand.Rand)) func(Draw, *rand.Rand) frontend.Circuit {
			return func(d Draw, rg *rand.Rand) frontend.Circuit {
				p, r := clone(readRows(d.L-1, d.T)), clone(readRows(d.L, d.T))
				f(d, p, r, rg)
				return attWitness(d, p, r, mt, tt)
			}
		}
		fixO := func(d Draw, p, r *Rows) {
			z, s := yOf(r[6])
			for _, c := range d.OJ {
				r[5][c] = trueDot(d.L, 3, c, z, s)
			}
			r[1] = add(p[0], r[5])
		}
		list = []attack{
			{"诚实对照", "accept", att(func(Draw, *Rows, *Rows, *rand.Rand) {})},
			{"整段随机编造(不跑模型)", "reject", att(func(d Draw, p, r *Rows, rg *rand.Rand) {
				for k := 5; k < 10; k++ {
					r[k] = fake(rg, r[k])
				}
				r[1] = add(p[0], r[5])
			})},
			{"跳过Q/K/V(真实值错位)", "reject", att(func(d Draw, p, r *Rows, _ *rand.Rand) { r[7], r[8], r[9] = roll(r[7]), roll(r[8]), roll(r[9]) })},
			{"跳过O(真实值错位)", "reject", att(func(d Draw, p, r *Rows, _ *rand.Rand) { r[5] = roll(r[5]); r[1] = add(p[0], r[5]) })},
			{"上一层输出换成别的token(重新提交)", "reject", func(d Draw, _ *rand.Rand) frontend.Circuit {
				return attWitness(d, readRows(d.L-1, (d.T+1)%T), readRows(d.L, d.T), mt, tt)
			}},
			{"提交后换数据(根不变)", "reject", func(d Draw, _ *rand.Rand) frontend.Circuit {
				r := clone(readRows(d.L, d.T))
				r[6][5] ^= 1
				m := attWitness(d, readRows(d.L-1, d.T), r, mt, tt)
				m.Trace = tt[TD][0]
				return m
			}},
			{"换用别的权重行", "reject", func(d Draw, _ *rand.Rand) frontend.Circuit {
				m := attWitness(d, readRows(d.L-1, d.T), readRows(d.L, d.T), mt, tt)
				w, s := weight(d.L, 3, (d.OJ[0]+1)%H)
				m.Out[0].W, m.Out[0].Sw = vars(w), s
				return m
			}},
			{"残差输出改1个元素", "reject", att(func(d Draw, p, r *Rows, rg *rand.Rand) {
				i := rg.Intn(H)
				r[1][i] = r[1][i] + 3
			})},
			{"k'未按位置旋转(直接用k)", "reject", att(func(d Draw, p, r *Rows, _ *rand.Rand) { r[11] = append([]uint16(nil), r[8]...) })},
			{"q'编造", "reject", att(func(d Draw, p, r *Rows, rg *rand.Rand) { r[10] = fake(rg, r[10]) })},
			{"k'/v整行编造(应付注意力电路)", "reject", att(func(d Draw, p, r *Rows, rg *rand.Rand) { r[11], r[9] = fake(rg, r[11]), fake(rg, r[9]) })},
			{"KV叶子与本行不一致", "reject", func(d Draw, rg *rand.Rand) frontend.Circuit {
				p, r := readRows(d.L-1, d.T), readRows(d.L, d.T)
				m := attWitness(d, p, r, mt, tt)
				bad := clone(r)
				bad[9] = fake(rg, r[9])
				b := attWitness(d, p, bad, mt, tt) // 树里放假的 v, 证明时出示真的行
				m.Trace, m.Prev.Path, m.KVPath = b.Trace, b.Prev.Path, b.KVPath
				m.N.Path = b.N.Path
				return m
			}},
			{"用别的位置的旋转表", "reject", func(d Draw, _ *rand.Rand) frontend.Circuit {
				m := attWitness(d, readRows(d.L-1, d.T), readRows(d.L, d.T), mt, tt)
				for i, x := range ropeRow((d.T + 1) % T) {
					m.Rope[i] = x
				}
				mt.path(modelIdx(0, 7, (d.T+1)%T+2), m.RopePath[:])
				return m
			}},
			{"对照:编造注意力输出y,其余照算(由C段抓)", "gap", att(func(d Draw, p, r *Rows, rg *rand.Rand) { r[6] = fake(rg, r[6]); fixO(d, p, r) })},
		}
	}
	switch name {
	case "gu", "dn":
		list = noiseAttacks(name, mt, tt)
	case "bind":
		list = bindAttacks(mt, tt)
	case "att", "mlp":
		if os.Getenv("HETU_EXTRA") == "1" {
			list = bindExtra(name, mt, tt)
		}
	case "atn":
		list = attnAttacks(mt, tt)
	case "in":
		list = inAttacks(tt)
	case "out":
		list = outAttacks(tt)
	}
	if v := os.Getenv("HETU_SHARD"); v != "" { // "i/k": 只跑第 i 份
		var i, k int
		fmt.Sscanf(v, "%d/%d", &i, &k)
		var part []attack
		for j, a := range list {
			if j%k == i {
				part = append(part, a)
			}
		}
		list = part
	}
	cs, e := frontend.Compile(field, r1cs.NewBuilder, shape(name), frontend.WithCapacity(3000000))
	must(e)
	for _, a := range list {
		pass, why := 0, map[string]int{}
		then := time.Now()
		errs := make([]error, n)
		var wg sync.WaitGroup
		slot := make(chan struct{}, 6)
		for i := range n {
			wg.Add(1)
			go func() {
				defer wg.Done()
				slot <- struct{}{}
				errs[i] = solve(cs, a.run(draw(fmt.Sprint(a.name, i)), rand.New(rand.NewSource(int64(i)))))
				<-slot
			}()
		}
		wg.Wait()
		for _, err := range errs {
			if err == nil {
				pass++
			} else {
				why[fmt.Sprintf("%.90s", err.Error())]++
			}
		}
		ok := a.want == "rate" || a.want == "gap" || a.want == "accept" && pass == n || a.want == "reject" && pass == 0
		fmt.Printf("RESULT %s | %s | 期望 %s | 通过 %d/%d | 符合 %v | %.1fs %v\n", name, a.name, a.want, pass, n, ok, time.Since(then).Seconds(), firstKey(why))
	}
}

func proveAll(name string, n int) {
	cs, pk := getKey(name)
	vk := getVK(name)
	prove := makeProver(cs, pk)
	mt, tt := modelTree(), traceTree()
	for i := range n {
		d := draw(fmt.Sprint("prove", i))
		t0 := time.Now()
		w, e := frontend.NewWitness(witnessFor(name, d, mt, tt), field)
		must(e)
		pub, e := w.Public()
		must(e)
		t1 := time.Now()
		p, e := prove(w)
		must(e)
		t2 := time.Now()
		must(verify(vk, p, pub))
		t3 := time.Now()
		// 任一公开量被改, 证明必须失效
		bad := 0
		raw, _ := pub.MarshalBinary()
		cnt := (len(raw) - 12) / 32
		for j := range cnt {
			x := append([]byte(nil), raw...)
			x[12+32*j+31] ^= 1
			q, _ := pub.Public()
			must(q.UnmarshalBinary(x))
			if verify(vk, p, q) != nil {
				bad++
			}
		}
		save(name+".proof", p)
		fmt.Printf("PROVE %s %d layer %d token %d witness_ms %.0f prove_ms %.0f verify_ms %.2f bytes %d public_tamper_rejected %d/%d\n", name, i, d.L, d.T, t1.Sub(t0).Seconds()*1e3, t2.Sub(t1).Seconds()*1e3, t3.Sub(t2).Seconds()*1e3, len(load(name+".proof")), bad, cnt)
	}
}
