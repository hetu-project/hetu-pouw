package main

import (
	"math/big"
	"math/rand"

	"github.com/consensys/gnark/frontend"
)

func attnAttacks(mt, tt Tree) []attack {
	// f 可改节点行与历史; 改完后攻击者重新提交整棵树
	at := func(f func(d Draw, r *Rows, h *Hist, rg *rand.Rand)) func(Draw, *rand.Rand) frontend.Circuit {
		return func(d Draw, rg *rand.Rand) frontend.Circuit {
			d.T = max(d.T, 256) // 历史足够长, 近似攻击才有意义
			r, h := clone(readRows(d.L, d.T)), history(d.L, d.G)
			f(d, r, h, rg)
			return atnWitness(d, r, h, tt)
		}
	}
	heads := func(d Draw, r *Rows, g func(q, y []uint16)) {
		for h := range 4 {
			o := (4*d.G + h) * HD
			g(r[10][o:o+HD], r[6][o:o+HD])
		}
	}
	honest := func(d Draw) *ATN { return atnWitness(d, readRows(d.L, d.T), history(d.L, d.G), tt) }
	tweak := func(f func(d Draw, m *ATN, rg *rand.Rand)) func(Draw, *rand.Rand) frontend.Circuit {
		return func(d Draw, rg *rand.Rand) frontend.Circuit {
			d.T = max(min(d.T, T-2), 256)
			m := honest(d)
			f(d, m, rg)
			return m
		}
	}
	ref := func(from func(d Draw) int) func(Draw, *rand.Rand) frontend.Circuit {
		return at(func(d Draw, r *Rows, h *Hist, _ *rand.Rand) {
			heads(d, r, func(q, y []uint16) { copy(y, attnRef(q, h, from(d), d.T)) })
		})
	}
	return []attack{
		{"诚实对照", "accept", func(d Draw, _ *rand.Rand) frontend.Circuit { return honest(d) }},
		{"对照:CPU按公式重算y", "accept", ref(func(Draw) int { return 0 })},
		{"编造注意力输出y,其余照算(原缺口)", "reject", at(func(d Draw, r *Rows, _ *Hist, rg *rand.Rand) { r[6] = fake(rg, r[6]) })},
		{"y真实值错位", "reject", at(func(d Draw, r *Rows, _ *Hist, _ *rand.Rand) { r[6] = roll(r[6]) })},
		{"复用上一token的y", "reject", at(func(d Draw, r *Rows, _ *Hist, _ *rand.Rand) { r[6] = readRows(d.L, d.T-1)[6] })},
		{"不算权重,直接平均", "reject", at(func(d Draw, r *Rows, h *Hist, _ *rand.Rand) {
			heads(d, r, func(_, y []uint16) { copy(y, attnRef(make([]uint16, HD), h, 0, d.T)) })
		})},
		{"y改1个元素(峰值的5%)", "reject", at(func(d Draw, r *Rows, _ *Hist, rg *rand.Rand) {
			heads(d, r, func(_, y []uint16) {
				m := 0.
				for _, v := range y {
					m = max(m, bfv(v), -bfv(v))
				}
				i := rg.Intn(HD)
				if v := bfv(y[i]); v > 0 { // 朝 0 的方向改, 不改变峰值
					y[i] = tobf(v - .05*m)
				} else {
					y[i] = tobf(v + .05*m)
				}
			})
		})},
		{"换掉q'(与y不符)", "reject", at(func(d Draw, r *Rows, _ *Hist, _ *rand.Rand) { r[10] = roll(r[10]) })},
		{"编造历史K/V,y不变", "reject", at(func(d Draw, r *Rows, h *Hist, rg *rand.Rand) {
			for j := range h {
				h[j] = fake(rg, h[j])
			}
		})},
		{"抬高Smax使权重归零", "reject", tweak(func(d Draw, m *ATN, _ *rand.Rand) {
			s := &m.Head[0]
			s.Max = new(big.Int).Add(s.Max.(*big.Int), new(big.Int).Mul(big.NewInt(400), sh(2*F)))
			for j := range d.T + 1 { // X 增加 400*C, 重算 N,F
				dot := dotBig(readRows(d.L, d.T)[10][4*d.G*HD:4*d.G*HD+HD], readRows(d.L, j)[11][d.G*HD:d.G*HD+HD])
				x := new(big.Int).Sub(s.Max.(*big.Int), dot)
				x.Mul(x, scoreC).Rsh(x, EU-FB)
				s.N[j], s.F[j] = new(big.Int).Rsh(x, FB), new(big.Int).And(x, big.NewInt(1<<FB-1))
			}
		})},
		{"遮罩:漏掉1个历史", "reject", tweak(func(d Draw, m *ATN, _ *rand.Rand) { m.Mask[d.T] = 0 })},
		{"遮罩:用未来token顶替", "reject", tweak(func(d Draw, m *ATN, _ *rand.Rand) { m.Mask[d.T], m.Mask[d.T+1] = 0, 1 })},
		{"改1个指数", "reject", tweak(func(d Draw, m *ATN, _ *rand.Rand) {
			m.Head[2].F[5] = new(big.Int).Xor(m.Head[2].F[5].(*big.Int), big.NewInt(1))
		})},
		{"提交后换历史(根不变)", "reject", tweak(func(d Draw, m *ATN, rg *rand.Rand) {
			j, i := rg.Intn(d.T), rg.Intn(2*HD)
			m.KV[j][i] = m.KV[j][i].(int) ^ 1
		})},
		{"历史与y一起编造且自洽,但根用诚实的", "reject", func(d Draw, rg *rand.Rand) frontend.Circuit {
			r, h := clone(readRows(d.L, d.T)), history(d.L, d.G)
			for j := range h {
				h[j] = fake(rg, h[j])
			}
			heads(d, r, func(q, y []uint16) { copy(y, attnRef(q, h, 0, d.T)) })
			m := atnWitness(d, r, h, tt)
			m.Trace = tt[TD][0]
			return m
		}},
		{"拿别的KV组来证", "reject", tweak(func(d Draw, m *ATN, _ *rand.Rand) { m.G = (d.G + 1) % 8 })},
		{"近似:只算后一半历史", "rate", ref(func(d Draw) int { return (d.T + 1) / 2 })},
		{"近似:只算最近128", "rate", ref(func(d Draw) int { return d.T - 127 })},
		{"偷工:32个头里编造10%", "rate", at(func(d Draw, r *Rows, _ *Hist, rg *rand.Rand) {
			f := fake(rg, r[6])
			for h := range 32 {
				if rg.Float64() < .1 {
					copy(r[6][h*HD:h*HD+HD], f[h*HD:])
				}
			}
		})},
		{"对照:历史与y一起编造(应由B段抓)", "gap", at(func(d Draw, r *Rows, h *Hist, rg *rand.Rand) {
			for j := range h {
				h[j] = fake(rg, h[j])
			}
			heads(d, r, func(q, y []uint16) { copy(y, attnRef(q, h, 0, d.T)) })
		})},
	}
}
