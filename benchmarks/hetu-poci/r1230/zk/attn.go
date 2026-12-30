// C = 注意力本体: 一个 (层, token, KV 组) 的 4 个头, q',k',v -> y, 全部 128 维。
// q' 与 y 来自 token 节点; k',v 来自同一棵树里按 (层,组,token) 排列的叶子, 512 个历史整段重算子树根。
// s=q'k'/sqrt(128); w=2^-((Smax-s)log2e) (12 位小数, 相对误差 <2^-13); 要求 |y*Σw - Σwv| <= Σw*(max|y|/64 + |y|/256)
package main

import (
	"math"
	"math/big"

	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/std/lookup/logderivlookup"
)

const (
	KVBase = 1 << (TL + 8) // KV 叶子在承诺树中的起点
	HD     = 128
	CB     = 20 // log2e/sqrt(128) 的定点位数
	FB     = 12 // 指数小数位
	EU     = 2*F + CB
	NTab   = 1024
)

var scoreC = fix(math.Log2E/math.Sqrt(128), CB)

func fracTab(i int) int64 { return int64(math.Round(math.Exp2(24 - (float64(i)+.5)/(1<<FB)))) }
func intTab(n int) int64 {
	if n > 24 {
		return 0
	}
	return 1 << (24 - n)
}

type Head struct {
	Max  V
	N, F [T]V
	YM   V
	Sign [HD]V
}
type ATN struct {
	Trace, L, T, G V `gnark:",public"`
	N              Node
	Qr, Y          []V
	KV             [][]V // [T][256] = k'(128) | v(128)
	Path           [TD - TL]V
	Mask           [T]V
	Head           [4]Head
}

func (c *ctx) kvLeaf(kv []V) V { return c.row(append(append([]V{}, kv...), 303)) }
func (c *ctx) kvBits(token []V, g, l V) []V {
	b := append(append(append([]V{}, token...), c.api.ToBinary(g, 3)...), c.api.ToBinary(l, 5)...)
	return append(b, 1)
}

func (m *ATN) Define(api frontend.API) error {
	c := newCtx(api, false)
	api.AssertIsEqual(c.row(m.Y), m.N.Rows[6])
	api.AssertIsEqual(c.row(m.Qr), m.N.Rows[10])
	c.node(&m.N, api.Add(m.L, 1), m.T, m.Trace)
	ys, qs := c.val.Lookup(m.Y...), c.val.Lookup(m.Qr...) // 整行码范围
	leaves := make([]V, T)
	k, v := make([][]V, T), make([][]V, T)
	for j := range leaves {
		leaves[j] = c.kvLeaf(m.KV[j])
		x := c.val.Lookup(m.KV[j]...)
		k[j], v[j] = x[:HD], x[HD:]
	}
	for len(leaves) > 1 {
		up := make([]V, len(leaves)/2)
		for i := range up {
			up[i] = c.hash(leaves[2*i], leaves[2*i+1])
		}
		leaves = up
	}
	api.AssertIsEqual(c.climb(leaves[0], c.kvBits(nil, m.G, m.L), m.Path[:]), m.Trace)
	// 因果遮罩: 前 T+1 个为 1, 其余为 0
	api.AssertIsEqual(m.Mask[0], 1)
	var cnt V = 1
	for j := 1; j < T; j++ {
		api.AssertIsBoolean(m.Mask[j])
		api.AssertIsEqual(api.Mul(m.Mask[j], api.Sub(1, m.Mask[j-1])), 0)
		cnt = api.Add(cnt, m.Mask[j])
	}
	api.AssertIsEqual(cnt, api.Add(m.T, 1))
	ft, nt := logderivlookup.New(api), logderivlookup.New(api)
	for i := range 1 << FB {
		ft.Insert(fracTab(i))
	}
	for i := range NTab {
		nt.Insert(intTab(i))
	}
	gb := api.ToBinary(m.G, 3)
	sel := func(row []V, h, d int) V { // row[(4G+h)*128+d]
		var x [8]V
		for g := range x {
			x[g] = row[(4*g+h)*HD+d]
		}
		for b, n := 0, 4; n > 0; b, n = b+1, n/2 {
			for i := range n {
				x[i] = api.Select(gb[b], x[2*i+1], x[2*i])
			}
		}
		return x[0]
	}
	for h := range m.Head {
		s := &m.Head[h]
		q, y := make([]V, HD), make([]V, HD)
		for d := range q {
			q[d], y[d] = sel(qs, h, d), sel(ys, h, d)
		}
		fr, in := ft.Lookup(s.F[:]...), nt.Lookup(s.N[:]...)
		acc := make([]V, HD)
		for d := range acc {
			acc[d] = 0
		}
		var sum V = 0
		for j := range T {
			var dot V = 0
			for d := range q {
				dot = api.Add(dot, api.Mul(q[d], k[j][d]))
			}
			x := api.Mul(api.Mul(m.Mask[j], api.Sub(s.Max, dot)), scoreC)
			c.rc.Check(api.Sub(x, api.Mul(s.N[j], sh(EU)), api.Mul(s.F[j], sh(EU-FB))), EU-FB)
			w := api.Mul(m.Mask[j], api.Mul(fr[j], in[j]))
			sum = api.Add(sum, w)
			for d := range acc {
				acc[d] = api.Add(acc[d], api.Mul(w, v[j][d]))
			}
		}
		c.rc.Check(api.Sub(sum, sh(47)), 60) // 至少一个历史的权重没有被压到 0, 防止抬高 Smax
		var zero V = 1
		for d := range y {
			a := c.signed(y[d], s.Sign[d])
			c.rc.Check(a, F+15)
			zero = api.Mul(zero, api.Sub(a, s.YM))
		}
		api.AssertIsEqual(zero, 0)
		peak := api.Mul(s.YM, sum, 4)
		for d := range y {
			t := api.Mul(y[d], sum)
			bound := api.Add(c.signed(t, s.Sign[d]), peak)
			diff := api.Mul(api.Sub(t, acc[d]), 256)
			c.rc.Check(api.Add(bound, diff), 125)
			c.rc.Check(api.Sub(bound, diff), 125)
		}
	}
	return nil
}

// ---- 见证 ----
type Hist [T][]uint16 // 每个 token: k'(128) | v(128)

func leafKV(x []uint16) E   { return hsh(pack16(append(append([]uint16{}, x...), 303))...) }
func kvIdx(l, g, j int) int { return KVBase | l<<(TL+3) | g<<TL | j }
func kvOf(r *Rows, g int) []uint16 {
	return append(append([]uint16{}, r[11][g*HD:g*HD+HD]...), r[9][g*HD:g*HD+HD]...)
}
func history(l, g int) *Hist {
	h := new(Hist)
	par(T, func(j int) { h[j] = kvOf(readRows(l, j), g) })
	return h
}
func dotBig(a, b []uint16) *big.Int {
	s := new(big.Int)
	for i := range a {
		s.Add(s, mulBig(fixed(a[i]), fixed(b[i])))
	}
	return s
}
func headWitness(q, y []uint16, kv *Hist, tok int) (h Head) {
	s := make([]*big.Int, tok+1)
	par(tok+1, func(j int) { s[j] = dotBig(q, kv[j][:HD]) })
	mx := s[0]
	for _, x := range s {
		if x.Cmp(mx) > 0 {
			mx = x
		}
	}
	h.Max = mx
	for j := range T {
		h.N[j], h.F[j] = 0, 0
		if j <= tok {
			x := new(big.Int).Sub(mx, s[j])
			x.Mul(x, scoreC).Rsh(x, EU-FB)
			h.N[j], h.F[j] = new(big.Int).Rsh(x, FB), new(big.Int).And(x, big.NewInt(1<<FB-1))
		}
	}
	m := new(big.Int)
	for d := range y {
		h.Sign[d] = int(y[d] >> 15)
		if a := new(big.Int).Abs(fixed(y[d])); a.Cmp(m) > 0 {
			m = a
		}
	}
	h.YM = m
	return
}

// 浮点参考值, 攻击者用来"算对一部分"
func attnRef(q []uint16, kv *Hist, from, tok int) []uint16 {
	s, mx := make([]float64, tok+1), math.Inf(-1)
	for j := from; j <= tok; j++ {
		for d := range HD {
			s[j] += bfv(q[d]) * bfv(kv[j][d]) / math.Sqrt(128)
		}
		mx = math.Max(mx, s[j])
	}
	o, w := make([]float64, HD), 0.
	for j := from; j <= tok; j++ {
		e := math.Exp(s[j] - mx)
		w += e
		for d := range o {
			o[d] += e * bfv(kv[j][HD+d])
		}
	}
	y := make([]uint16, HD)
	for d := range y {
		y[d] = tobf(o[d] / w)
	}
	return y
}
func atnWitness(d Draw, r *Rows, kv *Hist, tt Tree) *ATN {
	m := &ATN{L: d.L, T: d.T, G: d.G, Qr: vars(r[10]), Y: vars(r[6]), KV: make([][]V, T)}
	i := traceIdx(d.L, d.T)
	m.N, _ = nodeWitness(i, r, tt)
	lf := make([]E, T)
	par(T, func(j int) { lf[j] = leafKV(kv[j]) })
	ch := map[int]E{i: nodeHash(i, r.hashes())}
	for j := range kv {
		m.KV[j] = vars(kv[j])
		m.Mask[j] = 0
		if j <= d.T {
			m.Mask[j] = 1
		}
		if at := kvIdx(d.L, d.G, j); tt[0][at] != lf[j] {
			ch[at] = lf[j]
		}
	}
	at := tt.patched(ch)
	for k := range TD {
		m.N.Path[k] = at(k, i>>k^1)
	}
	for k := range m.Path {
		m.Path[k] = at(k+TL, kvIdx(d.L, d.G, 0)>>(k+TL)^1)
	}
	m.Trace = at(TD, 0)
	for h := range m.Head {
		o := (4*d.G + h) * HD
		m.Head[h] = headWitness(r[10][o:o+HD], r[6][o:o+HD], kv, d.T)
	}
	return m
}
func shapeATN() *ATN {
	m := &ATN{Qr: mk(H), Y: mk(H), KV: make([][]V, T)}
	for j := range m.KV {
		m.KV[j] = mk(2 * HD)
	}
	return m
}
