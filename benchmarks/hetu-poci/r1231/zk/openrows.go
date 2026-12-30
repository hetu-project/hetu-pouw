// FP8 中奖绑定的验证端: 不新增电路。
// rows  : 矿工打开记录里 (L, tok) 的若干行原文 (gu 用 mid; dn 用 Gate、Up), 验证者核对它们属于已承诺的记录根。
// leaves: 核对抽奖矩阵的任意叶子属于凭证公开的 BLAKE3 根 (Pearl 的树: 奇数个节点时末尾直接上移)。
package main

import (
	"encoding/binary"
	"encoding/hex"
	"fmt"
)

type rowOpen struct {
	Tok  int
	Salt string
	Hash [NR]string
	Path [TD]string
	Data map[string][]byte // 行编号 -> 小端 uint16
}
type leafOpen struct {
	I    int
	Data []byte
	Sib  []string
}

func openRow(tt Tree, l, tok int, kinds []int) rowOpen {
	r, i := readRows(l, tok), traceIdx(l, tok)
	o := rowOpen{Tok: tok, Salt: b32(saltOf(i)), Data: map[string][]byte{}}
	for k, h := range r.hashes() {
		o.Hash[k] = b32(h)
	}
	for k := range o.Path {
		o.Path[k] = b32(tt[k][i>>k^1])
	}
	for _, k := range kinds {
		var b []byte
		for _, v := range r[k] {
			b = binary.LittleEndian.AppendUint16(b, v)
		}
		o.Data[fmt.Sprint(k)] = b
	}
	return o
}
func elem(s string) E { return el(big32(s)) }
func checkRow(o rowOpen, l int, kinds []int, root string) error {
	if l < 0 || l >= 32 || o.Tok < 0 || o.Tok >= T || len(o.Data) != len(kinds) {
		return fmt.Errorf("bad position")
	}
	in := []E{el(301), elem(o.Salt)}
	for _, h := range o.Hash {
		in = append(in, elem(h))
	}
	for _, k := range kinds {
		d := o.Data[fmt.Sprint(k)]
		if len(d) != 2*width[k] || b32(hsh(pack16(u16s(d))...)) != o.Hash[k] {
			return fmt.Errorf("row %d does not match", k)
		}
	}
	x, i := hsh(in...), traceIdx(l, o.Tok)
	for k, s := range o.Path {
		if i>>k&1 == 1 {
			x = hsh(elem(s), x)
		} else {
			x = hsh(x, elem(s))
		}
	}
	if b32(x) != root {
		return fmt.Errorf("not in the committed record")
	}
	return nil
}
func checkLeaf(o leafOpen, key, root string, n int) error {
	k := le32(unhex(key))
	if len(o.Data) != 1024 || n < 2 || o.I < 0 || o.I >= n {
		return fmt.Errorf("bad leaf")
	}
	h := k
	for j := range 16 {
		var m [16]uint32
		for i := range m {
			m[i] = binary.LittleEndian.Uint32(o.Data[64*j+4*i:])
		}
		f := uint32(16)
		if j == 0 {
			f |= 1
		} else if j == 15 {
			f |= 2
		}
		h = b3Native(h, m, uint32(o.I), 64, f)
	}
	i, s := o.I, o.Sib
	for ; n > 1; n, i = (n+1)/2, i/2 {
		if i == n-1 && n%2 == 1 {
			continue
		}
		if len(s) == 0 || len(s[0]) != 64 {
			return fmt.Errorf("short path")
		}
		q, r := le32(unhex(s[0])), uint32(0)
		s = s[1:]
		if n == 2 {
			r = 8
		}
		if i%2 == 1 {
			h = b3Parent(k, q, h, r)
		} else {
			h = b3Parent(k, h, q, r)
		}
	}
	var b []byte
	for _, w := range h {
		b = binary.LittleEndian.AppendUint32(b, w)
	}
	if len(s) != 0 || hex.EncodeToString(b) != root {
		return fmt.Errorf("leaf not in the ticket")
	}
	return nil
}

// 指定抽查位置 (中奖必查): 只替换层和词, 通道仍由随机数决定
func (j job) draw() Draw {
	d := draw(j.Draw)
	if j.At != nil {
		if j.At[0] < 0 || j.At[0] >= 32 || j.At[1] < 0 || j.At[1] >= T {
			panic("bad position")
		}
		d.L, d.T = j.At[0], j.At[1]
	}
	return d
}
