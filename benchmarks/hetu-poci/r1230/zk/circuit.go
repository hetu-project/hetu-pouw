// 绑定电路。所有中间行只在轨迹树里提交一次; 每个算子的输入必须打开上一算子提交的同一行。
// A = MLP 段:  mid -> norm -> Gate/Up(随机通道) -> SiLU*Up(整行) -> Down(随机通道) -> out(整行)
// B = 注意力两侧: 上一层 out -> norm -> Q/K/V(随机通道); y -> O(随机通道) -> mid(整行)
// C = 注意力本体, 见 attn.go。首尾两端见 ends.go。
package main

import (
	"math/big"

	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/std/hash/poseidon2"
	"github.com/consensys/gnark/std/lookup/logderivlookup"
	"github.com/consensys/gnark/std/rangecheck"
)

type V = frontend.Variable

const (
	NR     = 11 // 节点内的行数: out,mid,g,u,d,o,y,q,k,v,q'
	H, I   = 4096, 14336
	F      = 36  // BF16 定点格 2^-36
	GW     = 56  // 权重尺度与 z 尺度的格 2^-56
	GP     = 72  // 乘积格 2^-72
	WB     = 110 // 量化区间检查位宽
	TD, MD = TL + 9, 22
	NG, ND = 4, 2 // A: Gate/Up 各 NG 个通道, Down ND 个
	NQ, NO = 2, 4 // B: Q/K/V 各 NQ 个, O NO 个
	GamG   = 839  // 8e-4 * 2^20
	GamD   = 210  // 2e-4 * 2^20
	GamQ   = 914  // 8.71e-4 * 2^20 (第三步 Q/K/V/O 标定值)
)

var siluVal [65536]*big.Int // 由 PyTorch 导出的 BF16 SiLU 表

func sh(n uint) *big.Int { return new(big.Int).Lsh(big.NewInt(1), n) }

type Quant struct{ S, T, Neg V } // 行尺度; 行内最大元素及其符号
type Dot struct {
	W    []V
	Sw   V
	Neg  V
	Path [MD]V
}
type Norm struct {
	G     []V
	Path  [MD]V
	Scale V
	Q     Quant
	Z     []V
}
type Node struct {
	Salt V
	Rows [NR]V
	Path [TD]V
}
type ctx struct {
	api                         frontend.API
	rc                          frontend.Rangechecker
	val, silu, lo, hi, dec, abs logderivlookup.Table
	lo7, hi7, dec7, abs7        logderivlookup.Table
}

func newCtx(api frontend.API, needSilu bool) *ctx {
	c := &ctx{api: api, rc: rangecheck.New(api), val: logderivlookup.New(api), lo: logderivlookup.New(api), hi: logderivlookup.New(api), dec: logderivlookup.New(api), abs: logderivlookup.New(api)}
	for i := range 65536 {
		c.val.Insert(fixed(uint16(i)))
	}
	if needSilu {
		c.silu = logderivlookup.New(api)
		for i := range 65536 {
			c.silu.Insert(siluVal[i])
		}
	}
	for i := range 256 {
		l, h := cell(i)
		c.lo.Insert(l)
		c.hi.Insert(h)
		c.dec.Insert(decode(i))
		c.abs.Insert(max(decode(i), -decode(i)))
	}
	if mode7 && needSilu {
		c.lo7, c.hi7, c.dec7, c.abs7 = logderivlookup.New(api), logderivlookup.New(api), logderivlookup.New(api), logderivlookup.New(api)
		for i := range 256 {
			l, h := cell7(i)
			v := int(int8(i)) * 512
			c.lo7.Insert(l)
			c.hi7.Insert(h)
			c.dec7.Insert(v)
			c.abs7.Insert(max(v, -v))
		}
	}
	return c
}
func (c *ctx) hash(xs ...V) V {
	h, err := poseidon2.New(c.api)
	must(err)
	h.Write(xs...)
	return h.Sum()
}
func (c *ctx) pack(x []V, bits, n int) []V {
	var out []V
	for i := 0; i < len(x); i += n {
		var p V = 0
		for j := min(i+n, len(x)) - 1; j >= i; j-- {
			p = c.api.Add(c.api.Mul(p, 1<<bits), x[j])
		}
		out = append(out, p)
	}
	return out
}
func (c *ctx) row(x []V) V { return c.hash(c.pack(x, 16, 15)...) }
func (c *ctx) climb(q V, bits, path []V) V {
	for i, h := range path {
		q = c.hash(c.api.Select(bits[i], h, q), c.api.Select(bits[i], q, h))
	}
	return q
}
func (c *ctx) node(n *Node, layerIdx, token, root V) {
	q := c.hash(append([]V{301, n.Salt}, n.Rows[:]...)...)
	bits := append(append(c.api.ToBinary(token, TL), c.api.ToBinary(layerIdx, 6)...), 0, 0, 0)
	c.api.AssertIsEqual(c.climb(q, bits, n.Path[:]), root)
}
func (c *ctx) signed(x, neg V) V {
	c.api.AssertIsBoolean(neg)
	return c.api.Select(neg, c.api.Neg(x), x)
}

// 每个 P[i] 必须落在其 FP8 码的取整区间 (按 S 缩放), 且 448*S 等于行内最大值。
func (c *ctx) quant(P, code []V, q Quant, slack *big.Int, seven bool) {
	api := c.api
	c.rc.Check(q.S, 100)
	tl, th, top := c.lo, c.hi, 448
	if seven {
		tl, th, top = c.lo7, c.hi7, 63
	}
	lo, hi := tl.Lookup(code...), th.Lookup(code...)
	var zero V = 1
	for i, p := range P {
		x := api.Mul(p, sh(18))
		c.rc.Check(api.Add(api.Sub(x, api.Mul(lo[i], q.S)), slack), WB)
		c.rc.Check(api.Add(api.Sub(api.Mul(hi[i], q.S), x), slack), WB)
		zero = api.Mul(zero, api.Sub(p, q.T))
	}
	api.AssertIsEqual(zero, 0)
	t := api.Mul(c.signed(q.T, q.Neg), 1024)
	c.rc.Check(api.Sub(t, api.Mul(top*1019, q.S)), WB)
	c.rc.Check(api.Sub(api.Mul(top*1029, q.S), t), WB)
}

// RMSNorm + FP8 量化, 整行; 返回 z 的整数值与绝对值
func (c *ctx) norm(x []V, n *Norm, layer V, which int, model V) ([]V, []V) {
	api := c.api
	g := c.val.Lookup(n.G...)
	leaf := c.hash(append([]V{203}, c.pack(n.G, 16, 15)...)...)
	api.AssertIsEqual(c.climb(leaf, c.modelBits(layer, 7, which), n.Path[:]), model)
	var ss V = eps0
	p := make([]V, H)
	for i := range x {
		ss = api.Add(ss, api.Mul(x[i], x[i]))
		p[i] = api.Mul(x[i], g[i])
	}
	seven := mode7 && which == 1
	c.quant(p, n.Z, n.Q, sh(55), seven)
	c.rc.Check(n.Scale, 64)
	a := api.Mul(n.Q.S, n.Q.S, sh(52))
	b := api.Mul(n.Scale, n.Scale, ss)
	d := api.Mul(api.Sub(a, b), 1<<14)
	c.rc.Check(api.Add(b, d), 240)
	c.rc.Check(api.Sub(b, d), 240)
	if seven {
		return c.dec7.Lookup(n.Z...), c.abs7.Lookup(n.Z...)
	}
	return c.dec.Lookup(n.Z...), c.abs.Lookup(n.Z...)
}
func (c *ctx) modelBits(layer V, kind int, ch V) []V {
	return append(append(c.api.ToBinary(ch, 14), c.api.ToBinary(kind, 3)...), c.api.ToBinary(layer, 5)...)
}

// 容差内积: |claim - s*sw*Σ| <= γ*s*sw*L1 + |claim|/256
func (c *ctx) dot(z, az []V, s V, gs uint, d *Dot, claim V, gamma int, layer V, kind int, ch, model V) {
	api := c.api
	tag := 201
	if len(d.W) == I {
		tag = 202
	}
	td, ta := c.dec, c.abs
	if mode7 && (kind == 4 || kind == 5) { // 7 位整数: 精确内积, 只允许 BF16 末位舍入
		tag, td, ta, gamma = 204, c.dec7, c.abs7, 1
	}
	leaf := c.hash(append([]V{tag, d.Sw}, c.pack(d.W, 8, 31)...)...)
	api.AssertIsEqual(c.climb(leaf, c.modelBits(layer, kind, ch), d.Path[:]), model)
	w, aw := td.Lookup(d.W...), ta.Lookup(d.W...)
	var sum, l1 V = 0, 0
	for i := range w {
		sum = api.Add(sum, api.Mul(z[i], w[i]))
		l1 = api.Add(l1, api.Mul(az[i], aw[i]))
	}
	k := api.Mul(s, d.Sw)
	unit := 18 + gs + GW - F
	mag := c.signed(claim, d.Neg)
	c.rc.Check(mag, F+15)
	diff := api.Mul(api.Sub(api.Mul(claim, sh(unit)), api.Mul(sum, k)), 1<<20)
	bound := api.Add(api.Mul(l1, k, gamma), api.Mul(mag, sh(unit+12)), sh(unit+20))
	c.rc.Check(api.Add(bound, diff), 200)
	c.rc.Check(api.Sub(bound, diff), 200)
}

// out = bf16(a+b), 整行
func (c *ctx) resid(a, b, out []V) {
	for i := range out {
		e := c.api.Sub(out[i], a[i], b[i])
		c.rc.Check(c.api.Sub(c.api.Add(c.api.Mul(out[i], out[i]), 1<<26), c.api.Mul(64516, e, e)), 104)
	}
}
func (c *ctx) pick(codes []V, idx ...V) []V {
	t := logderivlookup.New(c.api)
	for _, x := range codes {
		t.Insert(x)
	}
	return c.val.Lookup(t.Lookup(idx...)...)
}

type MLP struct {
	Model, Trace, L, T V     `gnark:",public"`
	GI                 [NG]V `gnark:",public"`
	DJ                 [ND]V `gnark:",public"`
	N                  Node
	Mid, D, Out, G, U  []V
	P                  []V
	Norm               Norm
	PQ                 Quant
	Gate, Up           [NG]Dot
	Down               [ND]Dot
}

func (m *MLP) Define(api frontend.API) error {
	c := newCtx(api, true)
	for k, r := range [][]V{m.Out, m.Mid, m.G, m.U, m.D} {
		api.AssertIsEqual(c.row(r), m.N.Rows[k])
	}
	c.node(&m.N, api.Add(m.L, 1), m.T, m.Trace)
	mid := c.val.Lookup(m.Mid...)
	z, az := c.norm(mid, &m.Norm, m.L, 1, m.Model)
	gs, us := c.pick(m.G, m.GI[:]...), c.pick(m.U, m.GI[:]...)
	for i := range NG {
		c.dot(z, az, m.Norm.Scale, GW, &m.Gate[i], gs[i], GamG, m.L, 4, m.GI[i], m.Model)
		c.dot(z, az, m.Norm.Scale, GW, &m.Up[i], us[i], GamG, m.L, 5, m.GI[i], m.Model)
	}
	si, u := c.silu.Lookup(m.G...), c.val.Lookup(m.U...)
	p := make([]V, I)
	for i := range p {
		p[i] = api.Mul(si[i], u[i])
	}
	c.quant(p, m.P, m.PQ, sh(59), false)
	pd, pa := c.dec.Lookup(m.P...), c.abs.Lookup(m.P...)
	ds := c.pick(m.D, m.DJ[:]...)
	for i := range ND {
		c.dot(pd, pa, m.PQ.S, GP, &m.Down[i], ds[i], GamD, m.L, 6, m.DJ[i], m.Model)
	}
	c.resid(mid, c.val.Lookup(m.D...), c.val.Lookup(m.Out...))
	return nil
}

type ATT struct {
	Model, Trace, L, T    V        `gnark:",public"`
	QI                    [3][NQ]V `gnark:",public"`
	OJ                    [NO]V    `gnark:",public"`
	Prev, N               Node
	X, Mid, O, Y, Q, K, W []V
	Qr, Kr                []V // 旋转后的 q', k'
	Rope                  [HD]V
	RopePath              [MD]V
	KVPath                [8][TD]V
	YZ                    []V
	Norm                  Norm
	YQ                    Quant
	Proj                  [3][NQ]Dot
	Out                   [NO]Dot
}

func (m *ATT) Define(api frontend.API) error {
	c := newCtx(api, false)
	api.AssertIsEqual(c.row(m.X), m.Prev.Rows[0])
	c.node(&m.Prev, m.L, m.T, m.Trace)
	for i, r := range [][]V{m.Mid, m.O, m.Y, m.Q, m.K, m.W, m.Qr} {
		api.AssertIsEqual(c.row(r), m.N.Rows[[]int{1, 5, 6, 7, 8, 9, 10}[i]])
	}
	c.node(&m.N, api.Add(m.L, 1), m.T, m.Trace)
	c.rotary(m)
	x := c.val.Lookup(m.X...)
	z, az := c.norm(x, &m.Norm, m.L, 0, m.Model)
	for k, r := range [][]V{m.Q, m.K, m.W} {
		c.val.Lookup(r...) // 码范围
		v := c.pick(r, m.QI[k][:]...)
		for i := range NQ {
			c.dot(z, az, m.Norm.Scale, GW, &m.Proj[k][i], v[i], GamQ, m.L, k, m.QI[k][i], m.Model)
		}
	}
	y := c.val.Lookup(m.Y...)
	p := make([]V, H)
	for i := range p {
		p[i] = api.Mul(y[i], sh(GP-F))
	}
	c.quant(p, m.YZ, m.YQ, sh(55), false)
	yd, ya := c.dec.Lookup(m.YZ...), c.abs.Lookup(m.YZ...)
	o := c.pick(m.O, m.OJ[:]...)
	for i := range NO {
		c.dot(yd, ya, m.YQ.S, GP, &m.Out[i], o[i], GamQ, m.L, 3, m.OJ[i], m.Model)
	}
	c.resid(x, c.val.Lookup(m.O...), c.val.Lookup(m.Mid...))
	return nil
}

// q'=R(T)q, k'=R(T)k 逐元素检查; 并把 token T 的 8 组 (k',v) 与 KV 叶子绑定
func (c *ctx) rotary(m *ATT) {
	api := c.api
	for _, x := range m.Rope {
		c.rc.Check(x, 32)
	}
	leaf := c.hash(append([]V{205}, c.pack(m.Rope[:], 32, 7)...)...)
	api.AssertIsEqual(c.climb(leaf, c.modelBits(m.L0(), 7, api.Add(m.T, 2)), m.RopePath[:]), m.Model)
	cs := make([]V, HD)
	for i := range cs {
		cs[i] = api.Sub(m.Rope[i], 1<<30)
	}
	slack := new(big.Int).Mul(sh(96), big.NewInt(64516)) // 绝对余量 2^-18
	check := func(in, out []V) {
		a, b := c.val.Lookup(in...), c.val.Lookup(out...)
		for h := 0; h < len(a); h += HD {
			for d := range HD / 2 {
				x, y, co, si := a[h+d], a[h+d+HD/2], cs[d], cs[d+HD/2]
				for i, want := range []V{api.Sub(api.Mul(x, co), api.Mul(y, si)), api.Add(api.Mul(y, co), api.Mul(x, si))} {
					o := api.Mul(b[h+d+i*HD/2], sh(30))
					e := api.Sub(o, want)
					c.rc.Check(api.Sub(api.Add(api.Mul(o, o), slack), api.Mul(64516, e, e)), 184)
				}
			}
		}
	}
	check(m.Q, m.Qr)
	check(m.K, m.Kr)
	tb := api.ToBinary(m.T, TL)
	for g := range m.KVPath {
		kv := append(append([]V{}, m.Kr[g*HD:g*HD+HD]...), m.W[g*HD:g*HD+HD]...)
		api.AssertIsEqual(c.climb(c.kvLeaf(kv), c.kvBits(tb, g, m.L), m.KVPath[g][:]), m.Trace)
	}
}
func (m *ATT) L0() V { return 0 } // 旋转表只存一份, 挂在第 0 层
