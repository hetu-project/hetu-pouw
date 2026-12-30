package main

import (
	"encoding/binary"
	"encoding/json"
	"math"
	"math/rand"

	"github.com/consensys/gnark/frontend"
)

type tweakInfo struct {
	Redraw_by_tweak struct{ Token, Channel, Ulp int }
}

// 重抽攻击里被微调过的那一行 (后续已照算)
func tweakRow(l int) (int, int, *Rows) {
	var w tweakInfo
	must(json.Unmarshal(load(winDir+"win.json"), &w))
	tok := w.Redraw_by_tweak.Token
	r, x, at := clone(readRows(l, tok)), u16s(load(winDir+"tweak.row")), 0
	for k := range 6 {
		r[k] = x[at : at+width[k]]
		at += width[k]
	}
	z := load(winDir + "tweak.z7")
	devOver.Store(rowKey(r[1]), dev{z[:H], float64(math.Float32frombits(binary.LittleEndian.Uint32(z[H:])))})
	return tok, w.Redraw_by_tweak.Channel, r
}

// 让 7 位量化恰好得到 z 的残差行 (把随机中奖行写进记录); 峰值留出 BF16 舍入的余地
func midFor(z []byte, l int) []uint16 {
	g, x := normRow(l, 1), make([]uint16, H)
	for i := range x {
		v := float64(int8(z[i]))
		x[i] = tobf(math.Copysign(math.Min(math.Abs(v), 62.8), v) / bfv(g[i]) / 4096)
	}
	ss, m := 0., 0.
	for _, v := range x {
		ss += bfv(v) * bfv(v)
	}
	rms := math.Sqrt(ss/H + 1e-5)
	for i, v := range x {
		m = math.Max(m, math.Abs(bfr(bfv(v)/rms*bfv(g[i]))))
	}
	devOver.Store(rowKey(x), dev{z, float64(float32(m) / 63)})
	return x
}
func plant(t *Ticket, l, row int) *Rows {
	r := clone(readRows(l, row%T))
	r[1] = midFor(t.A[row*H:row*H+H], l)
	return r
}
func bindAttacks(mt, tt Tree) []attack {
	h, rnd, tw := honestTicket(), ticket("random"), ticket("tweak")
	win := func(t *Ticket) [NBR]int { return [NBR]int{t.Rows[0], t.Rows[1]} }
	two := func(d Draw) [NBR]int { return [NBR]int{d.IT[0], d.IT[1]} }
	mk := func(t *Ticket, l int, rows [NBR]int, rec map[int]*Rows) *BIND {
		return bindWitness(t, l, rows, rec, mt, tt)
	}
	mixed := func(seed int64) *Ticket { // 只保留中奖两行为真, 其余随机
		t := &Ticket{Layer: h.Layer, Key: h.Key, Rows: h.Rows, A: append([]byte(nil), h.A...)}
		rg := rand.New(rand.NewSource(seed))
		for i := range t.A {
			if r := i / H; r != h.Rows[0] && r != h.Rows[1] {
				t.A[i] = byte(int8(rg.Intn(127) - 63))
			}
		}
		return t.seal()
	}
	mix := mixed(1)
	return []attack{
		{"诚实:中奖的两行", "accept", func(Draw, *rand.Rand) frontend.Circuit { return mk(h, h.Layer, win(h), nil) }},
		{"诚实:随机抽查两行", "accept", func(d Draw, _ *rand.Rand) frontend.Circuit { return mk(h, h.Layer, two(d), nil) }},
		{"随机矩阵中奖,拼进真实记录", "reject", func(Draw, *rand.Rand) frontend.Circuit { return mk(rnd, h.Layer, win(rnd), nil) }},
		{"冒充别的层", "reject", func(d Draw, _ *rand.Rand) frontend.Circuit { return mk(h, (h.Layer+1+d.L%31)%32, win(h), nil) }},
		{"冒充别的行号", "reject", func(d Draw, _ *rand.Rand) frontend.Circuit {
			m, b := mk(h, h.Layer, win(h), nil), mk(h, h.Layer, [NBR]int{(h.Rows[0] + 1 + d.T%500) % T, h.Rows[1]}, nil)
			m.Tok[0], m.N[0], m.Mid[0], m.Norm[0] = b.Tok[0], b.N[0], b.Mid[0], b.Norm[0] // 出示别的 token 的记录, 仍用原行的哈希路径
			return m
		}},
		{"冒充别的序列", "reject", func(d Draw, _ *rand.Rand) frontend.Circuit {
			m := mk(h, h.Layer, win(h), nil)
			m.Seq = 1 + d.T%15
			return m
		}},
		{"换成别的区块头的凭证", "reject", func(Draw, *rand.Rand) frontend.Circuit {
			m := mk(h, h.Layer, win(h), nil)
			m.Key, m.KeyB = mk(tw, h.Layer, win(h), nil).Key, mk(tw, h.Layer, win(h), nil).KeyB
			return m
		}},
		{"改凭证里的 1 个码", "reject", func(d Draw, _ *rand.Rand) frontend.Circuit {
			t := &Ticket{Layer: h.Layer, Key: h.Key, Rows: h.Rows, A: append([]byte(nil), h.A...)}
			i := h.Rows[0]*H + d.C[0]%H
			if t.A[i] = t.A[i] + 1; int8(t.A[i]) > 63 {
				t.A[i] -= 2
			}
			return mk(t.seal(), h.Layer, win(h), nil)
		}},
		{"提交后换记录(根不变)", "reject", func(Draw, *rand.Rand) frontend.Circuit {
			m := mk(rnd, h.Layer, win(rnd), map[int]*Rows{rnd.Rows[0]: plant(rnd, h.Layer, rnd.Rows[0]), rnd.Rows[1]: plant(rnd, h.Layer, rnd.Rows[1])})
			m.Trace = tt[TD][0]
			return m
		}},
		{"只有中奖两行是真的:查到其他行", "reject", func(d Draw, _ *rand.Rand) frontend.Circuit { return mk(mix, h.Layer, two(d), nil) }},
		{"对照:只有中奖两行是真的,只查中奖行", "gap", func(Draw, *rand.Rand) frontend.Circuit { return mk(mix, h.Layer, win(h), nil) }},
		{"对照:随机中奖行写进记录(应由投影电路抓)", "gap", func(Draw, *rand.Rand) frontend.Circuit {
			return mk(rnd, h.Layer, win(rnd), map[int]*Rows{rnd.Rows[0]: plant(rnd, h.Layer, rnd.Rows[0]), rnd.Rows[1]: plant(rnd, h.Layer, rnd.Rows[1])})
		}},
		{"重抽攻击:查中奖行和被改的行", "gap", func(d Draw, _ *rand.Rand) frontend.Circuit {
			tok, _, r := tweakRow(tw.Layer)
			rows := win(tw)
			if d.T%2 == 0 {
				rows[1] = tok
			}
			return mk(tw, tw.Layer, rows, map[int]*Rows{tok: r})
		}},
	}
}

// 追加到投影电路和 MLP 电路的两项
func bindExtra(name string, mt, tt Tree) []attack {
	tw, rnd := ticket("tweak"), ticket("random")
	l := tw.Layer
	if name == "mlp" {
		return []attack{{"重抽攻击:查被改的行", "gap", func(d Draw, _ *rand.Rand) frontend.Circuit {
			tok, _, r := tweakRow(l)
			d.L, d.T = l, tok
			return mlpWitness(d, r, mt, tt)
		}}}
	}
	return []attack{
		{"重抽攻击:查被改的行和被改的那个数", "gap", func(d Draw, _ *rand.Rand) frontend.Circuit {
			tok, ch, r := tweakRow(l)
			d.L, d.T, d.OJ[0] = l, tok, ch
			return attWitness(d, readRows(l-1, tok), r, mt, tt)
		}},
		{"重抽攻击:查下一层(其余照抄原记录)", "gap", func(d Draw, _ *rand.Rand) frontend.Circuit {
			tok, ch, r := tweakRow(l)
			d.L, d.T = l+1, tok
			if d.C[0]%2 == 0 {
				d.OJ[0] = ch
			}
			return attWitness(d, r, readRows(l+1, tok), mt, tt)
		}},
		{"随机中奖行写进记录", "reject", func(d Draw, _ *rand.Rand) frontend.Circuit {
			row := rnd.Rows[d.T%2]
			d.L, d.T = l, row
			p, r := readRows(l-1, row), plant(rnd, l, row)
			for i := range r[5] { // 连残差也凑平: O = mid - x
				r[5][i] = tobf(bfv(r[1][i]) - bfv(p[0][i]))
			}
			r[1] = add(p[0], r[5])
			return attWitness(d, p, r, mt, tt)
		}},
	}
}
