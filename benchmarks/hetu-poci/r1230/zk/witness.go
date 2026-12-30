package main

import (
	"crypto/sha256"
	"encoding/binary"
	"fmt"
	"math"
	"math/big"
	"os"
)

type Draw struct {
	L, T int
	GI   [NG]int
	DJ   [ND]int
	QI   [3][NQ]int
	OJ   [NO]int
	G    int
	IT   [NP]int // 输入端抽查的位置
	OT   int     // 输出端抽查的位置
	C    [NC]int
}

// 所有抽查位置都由信标导出 (测试以种子代替 ECVRF 输出; 拒绝采样去除取模偏差)
func draw(seed string) (d Draw) {
	n := uint32(0)
	next := func(m int) int {
		for {
			h := sha256.Sum256(append([]byte("hetu/audit/"+seed), byte(n), byte(n>>8)))
			n++
			x := binary.LittleEndian.Uint64(h[:])
			if x < math.MaxUint64/uint64(m)*uint64(m) {
				return int(x % uint64(m))
			}
		}
	}
	d.L, d.T = next(32), next(T)
	if v := os.Getenv("HETU_FORCE"); v != "" { // 测试用: 限定抽查范围 "最小层,最小token,最大token"
		var l, a, b int
		_, e := fmt.Sscanf(v, "%d,%d,%d", &l, &a, &b)
		must(e)
		d.L, d.T = l+d.L%(32-l), a+d.T%(b-a+1)
	}
	for i := range d.GI {
		d.GI[i] = next(I)
	}
	for i := range d.DJ {
		d.DJ[i] = next(H)
	}
	for k := range 3 {
		for i := range NQ {
			d.QI[k][i] = next(chans[k])
		}
	}
	for i := range d.OJ {
		d.OJ[i] = next(H)
	}
	d.G = next(8)
	for i := range d.IT {
		d.IT[i] = next(T)
	}
	d.OT = genP - 1 + next(T-genP+1)
	for i := range d.C {
		d.C[i] = next(Vocab)
	}
	return
}
func vars[X uint16 | byte](x []X) []V {
	v := make([]V, len(x))
	for i := range x {
		v[i] = int(x[i])
	}
	return v
}

var fp8Vals = func() (v [127]float64) {
	for i := range v {
		v[i] = float64(decode(i)) / 512
	}
	return
}()

func tofp8(x float64) byte {
	a := math.Min(math.Abs(x), 448)
	lo, hi := 0, 126
	for lo < hi {
		m := (lo + hi) / 2
		if fp8Vals[m] < a {
			lo = m + 1
		} else {
			hi = m
		}
	}
	if lo > 0 {
		l, h := a-fp8Vals[lo-1], fp8Vals[lo]-a
		if l < h || l == h && (lo-1)%2 == 0 {
			lo--
		}
	}
	if x < 0 {
		lo |= 128
	}
	return byte(lo)
}

// n[i]: BF16 中间值 (量化对象); exact[i]: 电路中的整数 P
func quantize(n []float64, exact []*big.Int, scaleS func(s float64) *big.Int, seven bool) ([]byte, float64, Quant) {
	m, at := 0., 0
	for i, x := range n {
		if math.Abs(x) > m {
			m, at = math.Abs(x), i
		}
	}
	inv := float32(1. / 448)
	s := float64(float32(m) * inv) // 与显卡一致: torch 在 CUDA 上把除以标量算成乘以倒数
	if seven {
		s = float64(float32(m) / 63)
	}
	z := make([]byte, len(n))
	for i, x := range n {
		z[i] = tofp8(float64(float32(x) / float32(s)))
		if seven {
			z[i] = byte(int8(math.RoundToEven(float64(float32(x) / float32(s)))))
		}
	}
	neg := 0
	if exact[at].Sign() < 0 {
		neg = 1
	}
	return z, s, Quant{scaleS(s), exact[at], neg}
}
func mulBig(a, b *big.Int) *big.Int { return new(big.Int).Mul(a, b) }
func bfr(x float64) float64         { return bfv(tobf(x)) }

func normWitness(x []uint16, l, which int, mt Tree) *Norm {
	g := normRow(l, which)
	ss := 0.
	for _, v := range x {
		ss += bfv(v) * bfv(v)
	}
	rms := math.Sqrt(ss/H + 1e-5)
	n, p := make([]float64, H), make([]*big.Int, H)
	for i := range x {
		n[i] = bfr(bfv(x[i]) / rms * bfv(g[i]))
		p[i] = mulBig(fixed(x[i]), fixed(g[i]))
	}
	z, s, q := quantize(n, p, func(s float64) *big.Int { return fix(s*rms, GP) }, mode7 && which == 1)
	if mode7 && which == 1 {
		if dz, ds, ok := devCodes(x, l); ok {
			z, s, q.S = dz, ds, fix(ds*rms, GP)
		}
	}
	w := &Norm{G: vars(g), Scale: fix(s, GW), Q: q, Z: vars(z)}
	mt.path(modelIdx(l, 7, which), w.Path[:])
	return w
}
func dotWitness(l, k, ch int, claim uint16, mt Tree) Dot {
	w, s := weight(l, k, ch)
	d := Dot{W: vars(w), Sw: s, Neg: int(claim >> 15)}
	mt.path(modelIdx(l, k, ch), d.Path[:])
	return d
}
func nodeWitness(i int, r *Rows, tt Tree) (Node, E) {
	h := r.hashes()
	n := Node{Salt: saltOf(i)}
	for k := range h {
		n.Rows[k] = h[k]
	}
	tt.path(i, n.Path[:])
	return n, tt.rootWith(i, nodeHash(i, h))
}
func mlpWitness(d Draw, r *Rows, mt, tt Tree) *MLP {
	m := &MLP{Model: mt[MD][0], L: d.L, T: d.T, Mid: vars(r[1]), D: vars(r[4]), Out: vars(r[0]), G: vars(r[2]), U: vars(r[3])}
	n, root := nodeWitness(traceIdx(d.L, d.T), r, tt)
	m.N, m.Trace = n, root
	m.Norm = *normWitness(r[1], d.L, 1, mt)
	f, p := make([]float64, I), make([]*big.Int, I)
	for i := range f {
		f[i] = bfr(siluF[r[2][i]] * bfv(r[3][i]))
		p[i] = mulBig(siluVal[r[2][i]], fixed(r[3][i]))
	}
	z, _, q := quantize(f, p, func(s float64) *big.Int { return fix(s, GP) }, false)
	m.P, m.PQ = vars(z), q
	for i, c := range d.GI {
		m.GI[i] = c
		m.Gate[i], m.Up[i] = dotWitness(d.L, 4, c, r[2][c], mt), dotWitness(d.L, 5, c, r[3][c], mt)
	}
	for i, c := range d.DJ {
		m.DJ[i] = c
		m.Down[i] = dotWitness(d.L, 6, c, r[4][c], mt)
	}
	return m
}

func attWitness(d Draw, prev, r *Rows, mt, tt Tree) *ATT {
	m := &ATT{Model: mt[MD][0], L: d.L, T: d.T, X: vars(prev[0]), Mid: vars(r[1]), O: vars(r[5]), Y: vars(r[6]), Q: vars(r[7]), K: vars(r[8]), W: vars(r[9]), Qr: vars(r[10]), Kr: vars(r[11])}
	i, j := traceIdx(d.L-1, d.T), traceIdx(d.L, d.T)
	m.Prev, _ = nodeWitness(i, prev, tt)
	m.N, _ = nodeWitness(j, r, tt)
	ch := map[int]E{i: nodeHash(i, prev.hashes()), j: nodeHash(j, r.hashes())}
	for g := range 8 {
		ch[kvIdx(d.L, g, d.T)] = leafKV(kvOf(r, g))
	}
	at := tt.patched(ch) // 两个节点一起重新提交
	for k := range TD {
		m.Prev.Path[k], m.N.Path[k] = at(k, i>>k^1), at(k, j>>k^1)
	}
	for g := range 8 {
		for k := range TD {
			m.KVPath[g][k] = at(k, kvIdx(d.L, g, d.T)>>k^1)
		}
	}
	for i, x := range ropeRow(d.T) {
		m.Rope[i] = x
	}
	mt.path(modelIdx(0, 7, d.T+2), m.RopePath[:])
	m.Trace = at(TD, 0)
	m.Norm = *normWitness(prev[0], d.L, 0, mt)
	f, p := make([]float64, H), make([]*big.Int, H)
	for i := range f {
		f[i] = bfv(r[6][i])
		p[i] = mulBig(fixed(r[6][i]), sh(GP-F))
	}
	z, _, q := quantize(f, p, func(s float64) *big.Int { return fix(s, GP) }, false)
	m.YZ, m.YQ = vars(z), q
	for k := range 3 {
		for i, c := range d.QI[k] {
			m.QI[k][i] = c
			m.Proj[k][i] = dotWitness(d.L, k, c, r[7+k][c], mt)
		}
	}
	for i, c := range d.OJ {
		m.OJ[i] = c
		m.Out[i] = dotWitness(d.L, 3, c, r[5][c], mt)
	}
	return m
}
func mk(n int) []V { return make([]V, n) }
func shapeMLP() *MLP {
	m := &MLP{Mid: mk(H), D: mk(H), Out: mk(H), G: mk(I), U: mk(I), P: mk(I), Norm: Norm{G: mk(H), Z: mk(H)}}
	for i := range NG {
		m.Gate[i].W, m.Up[i].W = mk(H), mk(H)
	}
	for i := range ND {
		m.Down[i].W = mk(I)
	}
	return m
}
func shapeATT() *ATT {
	m := &ATT{X: mk(H), Mid: mk(H), O: mk(H), Y: mk(H), Q: mk(H), K: mk(1024), W: mk(1024), Qr: mk(H), Kr: mk(1024), YZ: mk(H), Norm: Norm{G: mk(H), Z: mk(H)}}
	for k := range 3 {
		for i := range NQ {
			m.Proj[k][i].W = mk(H)
		}
	}
	for i := range NO {
		m.Out[i].W = mk(H)
	}
	return m
}
