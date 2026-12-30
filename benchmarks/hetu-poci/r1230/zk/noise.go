// A 路线: Gate/Up/Down 由 Pearl FP8 内核带噪计算, 单通道误差大, 改查 32 个随机通道的整体误差。
// GU : mid -> 归一化 -> Gate/Up 各 16 个通道
// DN : SiLU(g)*u -> Down 32 个通道 -> out = mid + d
// 不涉及 FP8 量化码: 权重与激活都用登记/提交的 BF16 原值做精确内积, 与标定门槛的公式一致:
//
//	D = c - Σ a·w ;  n² = |a|²|w|²/k · (α²+β²), α=(max|a|/rms(a)+5.66)/20, β=(max|w|/rms(w)+5.66)/20 ;  Σ D²/n² <= 32·T²
//
// a 按 rms 缩放后公式不变, 所以 GU 直接用 p = mid·g, D 换成 c·rms - Σ p·w。
package main

import (
	"fmt"
	"hash/fnv"
	"math"
	"math/big"
	"math/rand"
	"os"

	"github.com/consensys/gnark/constraint/solver"
	"github.com/consensys/gnark/frontend"
)

const (
	NCh  = 32
	GA   = 60 // 权重行登记的两个系数的格 2^-60
	TGU  = .1658279448747635
	TDN  = .107240816578269
	tagN = 210
)

var modeA = os.Getenv("HETU_A") == "1"

type NDot struct {
	W    []V
	A, B V // |w|²/k 与 |w|²β²/k, 登记权重时算好, 任何人可复核
	Path [MD]V
}
type NStat struct{ T, Neg, M, N2, R V } // 峰值及符号, 峰值上取整, 平方和上取整, 范数下取整
type GU struct {
	Model, Trace, L, T V          `gnark:",public"`
	GI, UI             [NCh / 2]V `gnark:",public"`
	N                  Node
	Mid, G, U, NG      []V
	NPath              [MD]V
	S                  V
	St                 NStat
	Dot                [NCh]NDot
}
type DN struct {
	Model, Trace, L, T V      `gnark:",public"`
	DI                 [NCh]V `gnark:",public"`
	N                  Node
	Mid, G, U, D, Out  []V
	St                 NStat
	Dot                [NCh]NDot
}

func init() { solver.RegisterHint(noiseHint) }

// 输入 (D+2^147, LHS, Den): 输出 D 的高位与余数; 第二种: ceil(LHS/Den)
func noiseHint(_ *big.Int, in, out []*big.Int) error {
	if len(in) == 1 {
		out[0].Rsh(in[0], 60)
		out[1].And(in[0], new(big.Int).Sub(sh(60), big.NewInt(1)))
		return nil
	}
	if in[1].Sign() == 0 {
		return fmt.Errorf("zero denominator")
	}
	out[0].Add(in[0], in[1])
	out[0].Sub(out[0], big.NewInt(1)).Div(out[0], in[1])
	return nil
}

// p: 格 2^-72 的输入行, 各元素绝对值 < 2^102 (调用者保证); scale: 64·rms, 格 2^-36
func (c *ctx) noisy(p []V, st *NStat, scale V, claims []V, dots []NDot, kind []int, ch []V, layer, model V, thr float64) {
	api := c.api
	var n2, zero V = 0, 1
	for _, x := range p {
		n2 = api.Add(n2, api.Mul(x, x))
		zero = api.Mul(zero, api.Sub(x, st.T))
	}
	api.AssertIsEqual(zero, 0)
	c.rc.Check(st.N2, 104)
	c.rc.Check(api.Sub(api.Mul(st.N2, sh(64)), n2), 64)
	c.rc.Check(st.R, 52)
	r2 := api.Mul(st.R, st.R)
	c.rc.Check(api.Sub(st.N2, r2), 54)
	c.rc.Check(api.Sub(api.Add(r2, api.Mul(st.R, 2)), st.N2), 54)
	c.rc.Check(st.M, 52)
	c.rc.Check(api.Sub(api.Mul(st.M, sh(32)), c.signed(st.T, st.Neg)), 32)
	k := api.Add(api.Mul(st.M, int(math.Round(math.Sqrt(float64(len(p)))*100))), api.Mul(api.Add(st.R, 1), 566))
	k2 := api.Mul(k, k)
	var total V = 0
	for i := range dots {
		d := &dots[i]
		leaf := c.hash(append([]V{tagN, d.A, d.B}, c.pack(d.W, 16, 15)...)...)
		api.AssertIsEqual(c.climb(leaf, c.modelBits(layer, kind[i], ch[i]), d.Path[:]), model)
		var sum V = 0
		for j, w := range c.val.Lookup(d.W...) {
			sum = api.Add(sum, api.Mul(p[j], w))
		}
		diff := api.Sub(api.Mul(claims[i], scale, sh(36)), api.Mul(sum, 64)) // 64·D, 格 2^-108
		h, err := api.Compiler().NewHint(noiseHint, 2, api.Add(diff, sh(147)))
		must(err)
		c.rc.Check(h[0], 88)
		c.rc.Check(h[1], 60)
		api.AssertIsEqual(api.Add(api.Mul(h[0], sh(60)), h[1]), api.Add(diff, sh(147)))
		e := api.Sub(h[0], sh(87)) // 格 2^-54
		lhs := api.Mul(e, e, 4000000, sh(56))
		den := api.Add(api.Mul(k2, d.A), api.Mul(st.N2, d.B, 4000000)) // 4e6·n², 格 2^-140
		u, err := api.Compiler().NewHint(noiseHint, 1, lhs, den)
		must(err)
		c.rc.Check(u[0], 25)
		c.rc.Check(api.Sub(api.Mul(u[0], den), lhs), 220)
		total = api.Add(total, u[0]) // 格 2^-24
	}
	c.rc.Check(api.Sub(budget(len(dots), thr), total), 32)
}
func budget(n int, thr float64) int64 { return int64(float64(n)*thr*thr*(1<<24)) + int64(n) }

func (m *GU) Define(api frontend.API) error {
	c := newCtx(api, false)
	api.AssertIsEqual(c.row(m.Mid), m.N.Rows[1])
	api.AssertIsEqual(c.row(m.G), m.N.Rows[2])
	api.AssertIsEqual(c.row(m.U), m.N.Rows[3])
	c.node(&m.N, api.Add(m.L, 1), m.T, m.Trace)
	leaf := c.hash(append([]V{203}, c.pack(m.NG, 16, 15)...)...)
	api.AssertIsEqual(c.climb(leaf, c.modelBits(m.L, 7, 1), m.NPath[:]), m.Model)
	x, g := c.val.Lookup(m.Mid...), c.val.Lookup(m.NG...)
	p := make([]V, H)
	var ss V = eps0
	for i := range p {
		p[i] = api.Mul(x[i], g[i])
		ss = api.Add(ss, api.Mul(x[i], x[i]))
	}
	c.sqrt(ss, m.S)
	claims := append(c.pick(m.G, m.GI[:]...), c.pick(m.U, m.UI[:]...)...)
	kind := make([]int, NCh)
	for i := range kind {
		kind[i] = 4 + i/(NCh/2)
	}
	c.noisy(p, &m.St, m.S, claims, m.Dot[:], kind, append(append([]V{}, m.GI[:]...), m.UI[:]...), m.L, m.Model, TGU)
	return nil
}

// S = floor(sqrt(ss)), 同时保证 ss < 2^121, 从而行内没有越界元素
func (c *ctx) sqrt(ss, s V) {
	c.rc.Check(s, 60)
	s2 := c.api.Mul(s, s)
	c.rc.Check(c.api.Sub(ss, s2), 62)
	c.rc.Check(c.api.Sub(c.api.Add(s2, c.api.Mul(s, 2)), ss), 62)
}
func (m *DN) Define(api frontend.API) error {
	c := newCtx(api, true)
	for k, r := range [][]V{m.Out, m.Mid, m.G, m.U, m.D} {
		api.AssertIsEqual(c.row(r), m.N.Rows[k])
	}
	c.node(&m.N, api.Add(m.L, 1), m.T, m.Trace)
	si, u := c.silu.Lookup(m.G...), c.val.Lookup(m.U...)
	p := make([]V, I)
	var a, b V = 0, 0
	for i := range p {
		p[i] = api.Mul(si[i], u[i])
		a, b = api.Add(a, api.Mul(si[i], si[i])), api.Add(b, api.Mul(u[i], u[i]))
	}
	c.rc.Check(a, 120) // 越界码在表里是 2^120, 平方和必然超出 (至多 14336 项, 其 2^240 倍数不会恰好绕回小数)
	c.rc.Check(b, 120)
	kind := make([]int, NCh)
	for i := range kind {
		kind[i] = 6
	}
	c.noisy(p, &m.St, sh(42), c.pick(m.D, m.DI[:]...), m.Dot[:], kind, m.DI[:], m.L, m.Model, TDN)
	c.resid(c.val.Lookup(m.Mid...), c.val.Lookup(m.D...), c.val.Lookup(m.Out...))
	return nil
}

// ---- 见证 ----
var kindsA = map[int]string{4: "G", 5: "U", 6: "D"}

func rawW(l, k, ch int) []uint16 {
	n := rowLen(k)
	return u16s(readAt(fmt.Sprintf("%s/w%d.%s", dataDir, l, kindsA[k]), int64(ch)*int64(n)*2, 2*n))
}
func coef(w []uint16) (*big.Int, *big.Int) {
	s, m, k := 0., 0., float64(len(w))
	for _, x := range w {
		v := bfv(x)
		s += v * v
		m = math.Max(m, math.Abs(v))
	}
	b := (m/math.Sqrt(s/k) + 5.66) / 20
	return fix(s/k, GA), fix(s/k*b*b, GA)
}
func leafA(w []uint16) E {
	a, b := coef(w)
	return hsh(append([]E{el(tagN), el(a), el(b)}, pack16(w)...)...)
}
func treeA(leaves []E) { // 挖矿的三类矩阵: 登记原始 BF16 权重
	for l := range 32 {
		for k, name := range kindsA {
			w, n := u16s(load(fmt.Sprintf("%s/w%d.%s", dataDir, l, name))), rowLen(k)
			par(chans[k], func(c int) { leaves[modelIdx(l, k, c)] = leafA(w[c*n : c*n+n]) })
		}
	}
}
func ndot(l, k, ch int, mt Tree) NDot {
	w := rawW(l, k, ch)
	d := NDot{W: vars(w)}
	d.A, d.B = coef(w)
	mt.path(modelIdx(l, k, ch), d.Path[:])
	return d
}
func ceilSh(x *big.Int, n uint) *big.Int {
	y := new(big.Int).Add(x, new(big.Int).Sub(sh(n), big.NewInt(1)))
	return y.Rsh(y, n)
}
func nstat(p []*big.Int) NStat {
	s, m := new(big.Int), new(big.Int)
	for _, x := range p {
		s.Add(s, mulBig(x, x))
		if x.CmpAbs(m) > 0 {
			m = x
		}
	}
	n2 := ceilSh(s, 64)
	neg := 0
	if m.Sign() < 0 {
		neg = 1
	}
	return NStat{T: m, Neg: neg, M: ceilSh(new(big.Int).Abs(m), 32), N2: n2, R: new(big.Int).Sqrt(n2)}
}
func midP(mid []uint16, l int) ([]*big.Int, *big.Int) {
	g, ss, p := normRow(l, 1), new(big.Int).Set(eps0), make([]*big.Int, H)
	for i := range p {
		x := fixed(mid[i])
		p[i] = mulBig(x, fixed(g[i]))
		ss.Add(ss, mulBig(x, x))
	}
	return p, ss.Sqrt(ss)
}
func actP(g, u []uint16) []*big.Int {
	p := make([]*big.Int, I)
	for i := range p {
		p[i] = mulBig(siluVal[g[i]], fixed(u[i]))
	}
	return p
}

type chA struct{ G, U, D [NCh]int }

func drawA(d Draw) (c chA) { // 由抽查随机数展开
	h := fnv.New64a()
	fmt.Fprint(h, d)
	r := rand.New(rand.NewSource(int64(h.Sum64()))) // 测试用; 正式规则由链上随机数展开
	for i := range NCh {
		c.G[i], c.U[i], c.D[i] = r.Intn(I), r.Intn(I), r.Intn(H)
	}
	return
}
func guWitness(d Draw, r *Rows, mt, tt Tree) *GU {
	c := drawA(d)
	m := &GU{Model: mt[MD][0], L: d.L, T: d.T, Mid: vars(r[1]), G: vars(r[2]), U: vars(r[3]), NG: vars(normRow(d.L, 1))}
	m.N, _ = nodeWitness(traceIdx(d.L, d.T), r, tt)
	m.Trace = tt.rootWith(traceIdx(d.L, d.T), nodeHash(traceIdx(d.L, d.T), r.hashes()))
	mt.path(modelIdx(d.L, 7, 1), m.NPath[:])
	p, s := midP(r[1], d.L)
	m.S, m.St = s, nstat(p)
	par(NCh, func(i int) {
		if i < NCh/2 {
			m.GI[i], m.Dot[i] = c.G[i], ndot(d.L, 4, c.G[i], mt)
		} else {
			m.UI[i-NCh/2], m.Dot[i] = c.U[i], ndot(d.L, 5, c.U[i], mt)
		}
	})
	return m
}
func dnWitness(d Draw, r *Rows, mt, tt Tree) *DN {
	c := drawA(d)
	m := &DN{Model: mt[MD][0], L: d.L, T: d.T, Out: vars(r[0]), Mid: vars(r[1]), G: vars(r[2]), U: vars(r[3]), D: vars(r[4]), St: nstat(actP(r[2], r[3]))}
	m.N, m.Trace = nodeWitness(traceIdx(d.L, d.T), r, tt)
	par(NCh, func(i int) { m.DI[i], m.Dot[i] = c.D[i], ndot(d.L, 6, c.D[i], mt) })
	return m
}
func shapeGU() *GU {
	m := &GU{Mid: mk(H), G: mk(I), U: mk(I), NG: mk(H)}
	for i := range m.Dot {
		m.Dot[i].W = mk(H)
	}
	return m
}
func shapeDN() *DN {
	m := &DN{Mid: mk(H), G: mk(I), U: mk(I), D: mk(H), Out: mk(H)}
	for i := range m.Dot {
		m.Dot[i].W = mk(I)
	}
	return m
}
