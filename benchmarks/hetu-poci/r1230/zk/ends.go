// 首尾两端。整段词序列只提交一次 (词叶子), 两个电路打开同一片叶子。
// IN : 订单里的词 + 回复里的词 = 提交的词序列; 随机 NP 个位置: 词向量表[id] == 第 0 层节点的行
// OUT: 最后一层残差 -> 归一化 -> 随机 NC 个词 + 输出词的打分; 全部 128256 个打分 <= 输出词的打分; 输出词 == 序列里的下一个词 (贪心解码)
// ends 树: [0,2^17) 词向量行, [2^17,2^18) 输出头行, 最后归一化行放在 id 131071。它和 model 树各登记一个根。
package main

import (
	"encoding/binary"
	"math/big"
	"os"

	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/std/lookup/logderivlookup"
)

const (
	Vocab   = 128256
	ED      = 18
	NW      = T + 1 // 词序列长度: 输入 + 生成
	NP, NC  = 16, 8
	NPre    = 16
	TokIdx  = 1 << (TL + 6)
	LogBase = 1 << (TL + 7)
	NormId  = 1<<17 - 1
	HeadB   = 1 << 17
)

func order16(i int) *big.Int { // BF16 码 -> 单调整数; 非有限值必然越界
	m := i & 0x7fff
	if m >= 0x7f80 {
		return sh(40)
	}
	if i >= 0x8000 {
		m = -m
	}
	return big.NewInt(int64(32768 + m))
}

type Words struct {
	Id   [NW]V
	Salt V
	Path [TD]V
}
type IN struct {
	Trace, Ends, Order, Resp V       `gnark:",public"`
	At                       [NP]V   `gnark:",public"`
	Pre                      [NPre]V `gnark:",public"` // 由链上随机数、矿工、序号算出的前缀, 紧跟在第 0 个词之后
	W                        Words
	P, SaltO, SaltR          V
	Mask                     [NW]V
	N                        [NP]Node
	EPath                    [NP][ED]V
}
type OUT struct {
	Trace, Ends, T, P V     `gnark:",public"`
	C                 [NC]V `gnark:",public"`
	W                 Words
	N                 Node
	X, G              []V
	GPath             [ED]V
	S                 V
	Lg                []V
	LSalt             V
	LPath             [TD]V
	Head              [NC + 1][]V
	HPath             [NC + 1][ED]V
	Neg               [NC + 1]V
}

func constBits(x, n int) []V {
	b := make([]V, n)
	for i := range b {
		b[i] = x >> i & 1
	}
	return b
}
func (c *ctx) words(w *Words, p, root V) logderivlookup.Table {
	t := logderivlookup.New(c.api)
	for _, x := range w.Id {
		c.rc.Check(x, 17)
		t.Insert(x)
	}
	leaf := c.hash(append([]V{306, w.Salt, p}, c.pack(w.Id[:], 17, 14)...)...)
	c.api.AssertIsEqual(c.climb(leaf, constBits(TokIdx, TD), w.Path[:]), root)
	return t
}
func (m *IN) Define(api frontend.API) error {
	c := newCtx(api, false)
	ids := c.words(&m.W, m.P, m.Trace)
	api.AssertIsEqual(m.Mask[0], 1)
	for j, x := range m.Pre {
		api.AssertIsEqual(x, m.W.Id[1+j])
		api.AssertIsEqual(m.Mask[1+j], 1)
	}
	var cnt V = 1
	a, b := make([]V, NW), make([]V, NW)
	for j := range m.Mask {
		if j > 0 {
			api.AssertIsBoolean(m.Mask[j])
			api.AssertIsEqual(api.Mul(m.Mask[j], api.Sub(1, m.Mask[j-1])), 0)
			cnt = api.Add(cnt, m.Mask[j])
		}
		a[j] = api.Mul(m.W.Id[j], m.Mask[j])
		b[j] = api.Sub(m.W.Id[j], a[j])
	}
	api.AssertIsEqual(cnt, m.P)
	api.AssertIsEqual(m.Mask[NW-1], 0) // 至少生成 1 个词
	api.AssertIsEqual(c.hash(append([]V{307, m.SaltO, m.P}, c.pack(a, 17, 14)...)...), m.Order)
	api.AssertIsEqual(c.hash(append([]V{308, m.SaltR, m.P}, c.pack(b, 17, 14)...)...), m.Resp)
	id := ids.Lookup(m.At[:]...)
	for i := range m.N {
		c.node(&m.N[i], 0, m.At[i], m.Trace)
		leaf := c.hash(206, m.N[i].Rows[0])
		api.AssertIsEqual(c.climb(leaf, append(api.ToBinary(id[i], 17), 0), m.EPath[i][:]), m.Ends)
	}
	return nil
}
func (m *OUT) Define(api frontend.API) error {
	c := newCtx(api, false)
	ids := c.words(&m.W, m.P, m.Trace)
	c.rc.Check(api.Sub(api.Add(m.T, 1), m.P), TL)
	api.AssertIsEqual(c.row(m.X), m.N.Rows[0])
	c.node(&m.N, 32, m.T, m.Trace)
	api.AssertIsEqual(c.climb(c.hash(208, c.row(m.G)), constBits(NormId, ED), m.GPath[:]), m.Ends)
	x, g := c.val.Lookup(m.X...), c.val.Lookup(m.G...)
	p := make([]V, H)
	var ss V = eps0
	for i := range p {
		p[i] = api.Mul(x[i], g[i])
		ss = api.Add(ss, api.Mul(x[i], x[i]))
	}
	c.rc.Check(m.S, 60) // S = floor(sqrt(Σx²+H·eps)), rms = S/64
	s2 := api.Mul(m.S, m.S)
	c.rc.Check(api.Sub(ss, s2), 62)
	c.rc.Check(api.Sub(api.Add(s2, api.Mul(m.S, 2)), ss), 62)
	// 打分行: 哈希绑定 + 输出词是最大值
	leaf := c.hash(append([]V{309, m.LSalt}, c.pack(m.Lg, 16, 15)...)...)
	api.AssertIsEqual(c.climb(leaf, append(append([]V{}, api.ToBinary(m.T, TL)...), constBits(LogBase>>TL, TD-TL)...), m.LPath[:]), m.Trace)
	ot, lt := logderivlookup.New(api), logderivlookup.New(api)
	for i := range 65536 {
		ot.Insert(order16(i))
	}
	for _, v := range m.Lg {
		lt.Insert(v)
	}
	ch := append([]V{ids.Lookup(api.Add(m.T, 1))[0]}, m.C[:]...)
	code := lt.Lookup(ch...)
	top := ot.Lookup(code[0])[0]
	for _, o := range ot.Lookup(m.Lg...) {
		c.rc.Check(api.Sub(top, o), 16)
	}
	// 抽中的词: |claim - Σ(x·g·w)/rms| <= |claim|/256 + 1/16
	claim := c.val.Lookup(code...)
	for i := range ch {
		api.AssertIsEqual(c.climb(c.hash(207, c.row(m.Head[i])), append(api.ToBinary(ch[i], 17), 1), m.HPath[i][:]), m.Ends)
		var sum V = 0
		for j, w := range c.val.Lookup(m.Head[i]...) {
			sum = api.Add(sum, api.Mul(p[j], w))
		}
		a := c.signed(claim[i], m.Neg[i])
		c.rc.Check(a, F+15)
		unit := api.Mul(m.S, sh(F))
		diff := api.Sub(api.Mul(claim[i], unit, 256), api.Mul(sum, 64*256))
		bound := api.Mul(unit, api.Add(a, sh(F+4)))
		c.rc.Check(api.Add(bound, diff), 160)
		c.rc.Check(api.Sub(bound, diff), 160)
	}
	return nil
}

// ---- 见证 ----
type Seq struct { // 攻击者可改的首尾数据
	Id []int
	P  int
}

func readSeq() Seq {
	b := load(dataDir + "/ids.bin")
	s := Seq{make([]int, NW), genP}
	for i := range s.Id {
		s.Id[i] = int(binary.LittleEndian.Uint32(b[4*i:]))
	}
	return s
}
func (s Seq) copy() Seq { return Seq{append([]int(nil), s.Id...), s.P} }
func (s Seq) hash(tag, salt int, keep func(j int) bool) E {
	in := []E{el(tag), saltOf(salt), el(s.P)}
	for i := 0; i < NW; i += 14 {
		p := new(big.Int)
		for j := min(i+14, NW) - 1; j >= i; j-- {
			p.Lsh(p, 17)
			if keep(j) {
				p.Add(p, big.NewInt(int64(s.Id[j])))
			}
		}
		in = append(in, el(p))
	}
	return hsh(in...)
}
func (s Seq) leaf() E  { return s.hash(306, TokIdx, func(int) bool { return true }) }
func (s Seq) order() E { return s.hash(307, TokIdx+1, func(j int) bool { return j < s.P }) }
func (s Seq) resp() E  { return s.hash(308, TokIdx+2, func(j int) bool { return j >= s.P }) }
func readLogits(t int) []uint16 {
	return u16s(readAt(dataDir+"/logits.bin", int64(t-genP+1)*Vocab*2, Vocab*2))
}
func logitLeaf(t int, x []uint16) E {
	return hsh(append([]E{el(309), saltOf(LogBase | t)}, pack16(x)...)...)
}
func endRow(kind string, i int) []uint16 {
	return u16s(readAt(dataDir+"/"+kind+".w", int64(i)*H*2, H*2))
}
func endsTree() Tree {
	leaves := make([]E, 1<<ED)
	cache := dataDir + "/ends.leaves"
	if b, err := os.ReadFile(cache); err == nil && len(b) == 32<<ED {
		par(1<<ED, func(i int) { must(leaves[i].SetBytesCanonical(b[32*i : 32*i+32])) })
		return grow(leaves)
	}
	par(Vocab, func(i int) {
		leaves[i] = hsh(el(206), hsh(pack16(endRow("emb", i))...))
		leaves[HeadB|i] = hsh(el(207), hsh(pack16(endRow("head", i))...))
	})
	leaves[NormId] = hsh(el(208), hsh(pack16(endRow("norm", 0))...))
	b := make([]byte, 32<<ED)
	par(1<<ED, func(i int) { x := leaves[i].Bytes(); copy(b[32*i:], x[:]) })
	must(os.WriteFile(cache, b, 0600))
	return grow(leaves)
}
func endLeaves(leaves []E) { // 诚实提交
	if _, err := os.Stat(dataDir + "/ids.bin"); err != nil {
		return // step5 的记录没有首尾数据
	}
	leaves[TokIdx] = readSeq().leaf()
	par(T-genP+1, func(i int) { leaves[LogBase|(genP-1+i)] = logitLeaf(genP-1+i, readLogits(genP-1+i)) })
}
func (w *Words) fill(s Seq, at func(k, i int) E) {
	for i, x := range s.Id {
		w.Id[i] = x
	}
	w.Salt = saltOf(TokIdx)
	for k := range w.Path {
		w.Path[k] = at(k, TokIdx>>k^1)
	}
}
func fillNode(i int, r *Rows, at func(k, i int) E) Node {
	h := r.hashes()
	n := Node{Salt: saltOf(i)}
	for k := range h {
		n.Rows[k] = h[k]
	}
	for k := range n.Path {
		n.Path[k] = at(k, i>>k^1)
	}
	return n
}

// row0 可替换某些位置的第 0 层行
func inWitness(d Draw, s Seq, row0 map[int][]uint16, et, tt Tree) *IN {
	m := &IN{Ends: et[ED][0], Order: s.order(), Resp: s.resp(), P: s.P, SaltO: saltOf(TokIdx + 1), SaltR: saltOf(TokIdx + 2)}
	for j := range m.Pre {
		m.Pre[j] = s.Id[1+j]
	}
	ch := map[int]E{TokIdx: s.leaf()}
	rows := func(t int) *Rows {
		r := readRows(-1, t)
		if x := row0[t]; x != nil {
			r[0] = x
		}
		return r
	}
	for t := range row0 {
		ch[t] = nodeHash(t, rows(t).hashes())
	}
	at := tt.patched(ch)
	m.Trace = at(TD, 0)
	m.W.fill(s, at)
	for j := range m.Mask {
		m.Mask[j] = 0
		if j < s.P {
			m.Mask[j] = 1
		}
	}
	for i, t := range d.IT {
		m.At[i] = t
		m.N[i] = fillNode(t, rows(t), at)
		et.path(s.Id[t], m.EPath[i][:])
	}
	return m
}
func outWitness(d Draw, s Seq, r *Rows, lg []uint16, et, tt Tree) *OUT {
	t := d.OT
	m := &OUT{Ends: et[ED][0], T: t, P: s.P, X: vars(r[0]), G: vars(endRow("norm", 0)), Lg: vars(lg), LSalt: saltOf(LogBase | t)}
	i := traceIdx(31, t)
	at := tt.patched(map[int]E{TokIdx: s.leaf(), i: nodeHash(i, r.hashes()), LogBase | t: logitLeaf(t, lg)})
	m.Trace = at(TD, 0)
	m.W.fill(s, at)
	m.N = fillNode(i, r, at)
	et.path(NormId, m.GPath[:])
	for k := range m.LPath {
		m.LPath[k] = at(k, (LogBase|t)>>k^1)
	}
	ss := new(big.Int).Set(eps0)
	for _, v := range r[0] {
		ss.Add(ss, mulBig(fixed(v), fixed(v)))
	}
	m.S = ss.Sqrt(ss)
	for i, c := range append([]int{s.Id[t+1]}, d.C[:]...) {
		if i > 0 {
			m.C[i-1] = c
		}
		m.Head[i] = vars(endRow("head", c))
		et.path(HeadB|c, m.HPath[i][:])
		m.Neg[i] = int(lg[c] >> 15)
	}
	return m
}
func shapeOUT() *OUT {
	m := &OUT{X: mk(H), G: mk(H), Lg: mk(Vocab)}
	for i := range m.Head {
		m.Head[i] = mk(H)
	}
	return m
}
