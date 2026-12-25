// D = 中奖绑定: 凭证公开的 BLAKE3 根 hash_a 在第 R0,R1 行打开后, 必须等于记录里 (L, token) 节点的 mid 经归一化、7 位量化得到的码。
// hash_b 不进电路: 权重公开, 验证者用登记的权重和凭证里的 key 直接重算。
// 两行属于同一条序列 Seq (行号 = Seq*512 + token), Trace 是该序列的承诺根。
package main

import (
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"math/big"
	"math/bits"

	"github.com/consensys/gnark/frontend"
	"github.com/consensys/gnark/std/math/uints"
)

const (
	NBR    = 2  // 每份证明绑定的行数
	RowLog = 13 // 8192 行
)

var b3IV = [8]uint32{0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A, 0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19}
var b3Perm = [16]int{2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8}
var b3G = [8][4]int{{0, 4, 8, 12}, {1, 5, 9, 13}, {2, 6, 10, 14}, {3, 7, 11, 15}, {0, 5, 10, 15}, {1, 6, 11, 12}, {2, 7, 8, 13}, {3, 4, 9, 14}}

type cv32 [8]uint32

func b3Native(h cv32, m [16]uint32, ctr, n, flags uint32) (o cv32) {
	v := [16]uint32{h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], b3IV[0], b3IV[1], b3IV[2], b3IV[3], ctr, 0, n, flags}
	for r := range 7 {
		for i, g := range b3G {
			a, b, c, d := g[0], g[1], g[2], g[3]
			v[a] += v[b] + m[2*i]
			v[d] = bits.RotateLeft32(v[d]^v[a], -16)
			v[c] += v[d]
			v[b] = bits.RotateLeft32(v[b]^v[c], -12)
			v[a] += v[b] + m[2*i+1]
			v[d] = bits.RotateLeft32(v[d]^v[a], -8)
			v[c] += v[d]
			v[b] = bits.RotateLeft32(v[b]^v[c], -7)
		}
		if r < 6 {
			var p [16]uint32
			for i := range p {
				p[i] = m[b3Perm[i]]
			}
			m = p
		}
	}
	for i := range o {
		o[i] = v[i] ^ v[i+8]
	}
	return
}
func le32(b []byte) (w cv32) {
	for i := range w {
		w[i] = binary.LittleEndian.Uint32(b[4*i:])
	}
	return
}
func b3Parent(key, l, r cv32, root uint32) cv32 {
	var m [16]uint32
	copy(m[:8], l[:])
	copy(m[8:], r[:])
	return b3Native(key, m, 0, 64, 16|4|root)
}
func b3Tree(a []byte, key cv32) [][]cv32 {
	lv := make([]cv32, len(a)/1024)
	par(len(lv), func(i int) {
		h := key
		for j := range 16 {
			var m [16]uint32
			for k := range m {
				m[k] = binary.LittleEndian.Uint32(a[i*1024+j*64+4*k:])
			}
			f := uint32(16)
			if j == 0 {
				f |= 1
			} else if j == 15 {
				f |= 2
			}
			h = b3Native(h, m, uint32(i), 64, f)
		}
		lv[i] = h
	})
	t := [][]cv32{lv}
	for len(lv) > 1 {
		up := make([]cv32, len(lv)/2)
		root := uint32(0)
		if len(up) == 1 {
			root = 8
		}
		for i := range up {
			up[i] = b3Parent(key, lv[2*i], lv[2*i+1], root)
		}
		t = append(t, up)
		lv = up
	}
	return t
}

// ---- 电路 ----
type u32 = uints.U32
type b3 struct{ *uints.BinaryField[u32] }

func ror8(x u32, k int) (y u32) { // 右旋 8k 位 = 字节换位
	for i := range y {
		y[i] = x[(i+k)%4]
	}
	return
}
func (f b3) compress(h [8]u32, m [16]u32, ctr u32, flags uint32) (o [8]u32) {
	var v [16]u32
	copy(v[:8], h[:])
	for i := range 4 {
		v[8+i] = uints.NewU32(b3IV[i])
	}
	v[12], v[13], v[14], v[15] = ctr, uints.NewU32(0), uints.NewU32(64), uints.NewU32(flags)
	for r := range 7 {
		for i, g := range b3G {
			a, b, c, d := g[0], g[1], g[2], g[3]
			v[a] = f.Add(v[a], v[b], m[2*i])
			v[d] = ror8(f.Xor(v[d], v[a]), 2)
			v[c] = f.Add(v[c], v[d])
			v[b] = f.Lrot(f.Xor(v[b], v[c]), 20)
			v[a] = f.Add(v[a], v[b], m[2*i+1])
			v[d] = ror8(f.Xor(v[d], v[a]), 1)
			v[c] = f.Add(v[c], v[d])
			v[b] = f.Lrot(f.Xor(v[b], v[c]), 25)
		}
		if r < 6 {
			var p [16]u32
			for i := range p {
				p[i] = m[b3Perm[i]]
			}
			m = p
		}
	}
	for i := range o {
		o[i] = f.Xor(v[i], v[i+8])
	}
	return
}
func (f b3) parent(key, l, r [8]u32, root uint32) [8]u32 {
	var m [16]u32
	copy(m[:8], l[:])
	copy(m[8:], r[:])
	return f.compress(key, m, uints.NewU32(0), 16|4|root)
}

type BIND struct {
	Model, Trace, L, Seq V        `gnark:",public"`
	Key, HashA           [2]V     `gnark:",public"` // 各 32 字节, 每 16 字节小端打包
	Tok                  [NBR]V   `gnark:",public"`
	KeyB                 [32]V
	Mid                  [NBR][]V
	Norm                 [NBR]Norm
	N                    [NBR]Node
	Sib                  [NBR][RowLog][32]V
}

func (m *BIND) Define(api frontend.API) error {
	c := newCtx(api, true)
	bf, e := uints.New[u32](api)
	must(e)
	f := b3{bf}
	load8 := func(x []V) (w [8]u32) {
		for i := range w {
			for j := range 4 {
				w[i][j] = bf.ByteValueOf(x[4*i+j])
			}
		}
		return
	}
	packed := func(w [8]u32, half int) V {
		var s V = 0
		for i := 15; i >= 0; i-- {
			s = api.Add(api.Mul(s, 256), bf.Value(w[4*half+i/4][i%4]))
		}
		return s
	}
	key := load8(m.KeyB[:])
	seq := api.ToBinary(m.Seq, RowLog-9)
	for h := range 2 {
		api.AssertIsEqual(packed(key, h), m.Key[h])
	}
	for r := range NBR {
		api.AssertIsEqual(c.row(m.Mid[r]), m.N[r].Rows[1])
		c.node(&m.N[r], api.Add(m.L, 1), m.Tok[r], m.Trace)
		c.norm(c.val.Lookup(m.Mid[r]...), &m.Norm[r], m.L, 1, m.Model) // 7 位码 Z 的取整区间与尺度
		idx := append(api.ToBinary(m.Tok[r], 9), seq...)
		row := api.FromBinary(idx...)
		var cv [4][8]u32
		for k := range cv {
			ctr := bf.ValueOf(api.Add(api.Mul(row, 4), k))
			cv[k] = key
			for j := range 16 {
				var w [16]u32
				for i := range w {
					for b := range 4 {
						w[i][b] = bf.ByteValueOf(m.Norm[r].Z[k*1024+j*64+4*i+b])
					}
				}
				fl := uint32(16)
				if j == 0 {
					fl |= 1
				} else if j == 15 {
					fl |= 2
				}
				cv[k] = f.compress(cv[k], w, ctr, fl)
			}
		}
		q := f.parent(key, f.parent(key, cv[0], cv[1], 0), f.parent(key, cv[2], cv[3], 0), 0)
		for k := range RowLog {
			s := load8(m.Sib[r][k][:])
			var lo, hi [8]u32
			for i := range q {
				for b := range 4 {
					x, y := bf.Value(q[i][b]), bf.Value(s[i][b])
					d := api.Mul(idx[k], api.Sub(y, x)) // idx=1: 自己在右
					lo[i][b], hi[i][b] = bf.ByteValueOf(api.Add(x, d)), bf.ByteValueOf(api.Sub(y, d))
				}
			}
			root := uint32(0)
			if k == RowLog-1 {
				root = 8
			}
			q = f.parent(key, lo, hi, root)
		}
		for h := range 2 {
			api.AssertIsEqual(packed(q, h), m.HashA[h])
		}
	}
	return nil
}

// ---- 见证 ----
type Ticket struct {
	Layer  int
	Key    string
	Hash_a string
	Rows   []int
	A      []byte     `json:"-"`
	T      [][]cv32   `json:"-"`
}

const winDir = "../win/"

func ticket(name string) *Ticket {
	t := new(Ticket)
	must(json.Unmarshal(load(winDir+name+".json"), t))
	t.A = load(winDir + name + ".A")
	t.T = b3Tree(t.A, le32(unhex(t.Key)))
	return t
}
func (t *Ticket) seal() *Ticket { // 按 A 重新算凭证根
	t.T = b3Tree(t.A, le32(unhex(t.Key)))
	b := make([]byte, 0, 32)
	for _, w := range t.T[len(t.T)-1][0] {
		b = binary.LittleEndian.AppendUint32(b, w)
	}
	t.Hash_a = hex.EncodeToString(b)
	return t
}
func unhex(s string) []byte { b, e := hex.DecodeString(s); must(e); return b }
func halves(b []byte) (o [2]V) {
	for h := range o {
		x := new(big.Int)
		for i := 15; i >= 0; i-- {
			x.Lsh(x, 8).Or(x, big.NewInt(int64(b[16*h+i])))
		}
		o[h] = x
	}
	return
}

// 声称凭证 t 的第 rows 行来自 (l, rows%512); rec 可替换记录行 (并重新提交)
func bindWitness(t *Ticket, l int, rows [NBR]int, rec map[int]*Rows, mt, tt Tree) *BIND {
	m := &BIND{Model: mt[MD][0], L: l, Seq: rows[0] / T, Key: halves(unhex(t.Key)), HashA: halves(unhex(t.Hash_a))}
	for i, b := range unhex(t.Key) {
		m.KeyB[i] = int(b)
	}
	ch := map[int]E{}
	for tok, r := range rec {
		ch[traceIdx(l, tok)] = nodeHash(traceIdx(l, tok), r.hashes())
	}
	at := tt.patched(ch)
	m.Trace = at(TD, 0)
	for i, row := range rows {
		tok := row % T
		r := rec[tok]
		if r == nil {
			r = readRows(l, tok)
		}
		m.Tok[i], m.Mid[i] = tok, vars(r[1])
		m.Norm[i] = *normWitness(r[1], l, 1, mt)
		m.N[i] = fillNode(traceIdx(l, tok), r, at)
		for k := range m.Sib[i] {
			for j, w := range t.T[k+2][row>>k^1] {
				for b := range 4 {
					m.Sib[i][k][4*j+b] = int(w >> (8 * b) & 255)
				}
			}
		}
	}
	return m
}
func shapeBIND() *BIND {
	m := new(BIND)
	for r := range NBR {
		m.Mid[r] = mk(H)
		m.Norm[r] = Norm{G: mk(H), Z: mk(H)}
	}
	return m
}
