package main

import (
	"math/rand"
	"sort"

	"github.com/consensys/gnark/frontend"
)

func preAt(d Draw) Draw { // 抽查位置固定为前缀所在的 1..16
	for i := range d.IT {
		d.IT[i] = 1 + i
	}
	return d
}

type act = func(d Draw, rg *rand.Rand) frontend.Circuit

func inAttacks(tt Tree) []attack {
	et := endsRoot()
	honest := func(d Draw) *IN { return inWitness(d, readSeq(), nil, et, tt) }
	seq := func(f func(d Draw, s *Seq, rg *rand.Rand)) act { // 改词序列并重新提交, 第 0 层的行不动
		return func(d Draw, rg *rand.Rand) frontend.Circuit {
			s := readSeq().copy()
			f(d, &s, rg)
			return inWitness(d, s, nil, et, tt)
		}
	}
	rows := func(f func(d Draw, t int, rg *rand.Rand) []uint16) act {
		return func(d Draw, rg *rand.Rand) frontend.Circuit {
			m := map[int][]uint16{}
			for _, t := range d.IT[:1] {
				m[t] = f(d, t, rg)
			}
			return inWitness(d, readSeq(), m, et, tt)
		}
	}
	return []attack{
		{"诚实对照", "accept", func(d Draw, _ *rand.Rand) frontend.Circuit { return honest(d) }},
		{"换掉抽中位置的词,模型输入不变", "reject", seq(func(d Draw, s *Seq, rg *rand.Rand) { s.Id[d.IT[3]] = rg.Intn(Vocab) })},
		{"整段词序列错位", "reject", seq(func(d Draw, s *Seq, _ *rand.Rand) { s.Id = append(s.Id[1:], s.Id[0]) })},
		{"随机编造词向量行", "reject", rows(func(d Draw, t int, rg *rand.Rand) []uint16 { return fake(rg, readRows(-1, t)[0]) })},
		{"词向量改1个元素", "reject", rows(func(d Draw, t int, rg *rand.Rand) []uint16 {
			x := append([]uint16(nil), readRows(-1, t)[0]...)
			x[rg.Intn(H)] ^= 1
			return x
		})},
		{"用别的词的词向量", "reject", rows(func(d Draw, t int, rg *rand.Rand) []uint16 { return endRow("emb", rg.Intn(Vocab)) })},
		{"自己另出一道题,却声称是用户订单", "reject", func(d Draw, rg *rand.Rand) frontend.Circuit {
			s, m := readSeq().copy(), map[int][]uint16{}
			for j := range genP { // 整段输入换掉, 词向量也跟着换, 内部完全自洽
				s.Id[j] = rg.Intn(Vocab)
				m[j] = endRow("emb", s.Id[j])
			}
			w := inWitness(d, s, m, et, tt)
			w.Order = readSeq().order()
			return w
		}},
		{"发给用户的回复与记录不同", "reject", func(d Draw, _ *rand.Rand) frontend.Circuit {
			m, s := honest(d), readSeq().copy()
			s.Id[genP+5]++
			m.Resp = s.resp()
			return m
		}},
		{"把生成的词算成输入", "reject", func(d Draw, _ *rand.Rand) frontend.Circuit {
			m, s := honest(d), readSeq()
			s.P = genP + 8
			b := inWitness(d, s, nil, et, tt)
			m.P, m.Mask = b.P, b.Mask
			return m
		}},
		{"用不存在的词号", "reject", seq(func(d Draw, s *Seq, _ *rand.Rand) { s.Id[d.IT[0]] = Vocab + 7 })},
		{"换错词号(出示另一行的路径)", "reject", func(d Draw, _ *rand.Rand) frontend.Circuit {
			m := honest(d)
			et.path((readSeq().Id[d.IT[0]]+1)%Vocab, m.EPath[0][:])
			return m
		}},
		{"提交后换词(根不变)", "reject", func(d Draw, _ *rand.Rand) frontend.Circuit {
			s := readSeq().copy()
			s.Id[d.IT[0]] ^= 1
			m := inWitness(d, s, map[int][]uint16{d.IT[0]: endRow("emb", s.Id[d.IT[0]])}, et, tt)
			m.Trace = tt[TD][0]
			return m
		}},
		{"诚实:查前缀的16个位置", "accept", func(d Draw, _ *rand.Rand) frontend.Circuit { return honest(preAt(d)) }},
		{"旧记录直接报成新名额(只改公开前缀)", "reject", func(d Draw, rg *rand.Rand) frontend.Circuit {
			m := honest(d)
			for j := range m.Pre {
				m.Pre[j] = 1000 + rg.Intn(99000)
			}
			return m
		}},
		{"旧记录改词不改模型输入,查前缀位置", "reject", func(d Draw, rg *rand.Rand) frontend.Circuit {
			s := readSeq().copy()
			for j := range NPre {
				s.Id[1+j] = 1000 + rg.Intn(99000)
			}
			return inWitness(preAt(d), s, nil, et, tt)
		}},
		{"前缀只换1个词", "reject", func(d Draw, rg *rand.Rand) frontend.Circuit {
			s, m := readSeq().copy(), honest(d)
			s.Id[1+rg.Intn(NPre)] ^= 1
			b := inWitness(d, s, nil, et, tt)
			m.Pre = b.Pre
			return m
		}},
		{"对照:前缀的词向量也照实换(由后面各层抓)", "gap", func(d Draw, rg *rand.Rand) frontend.Circuit {
			s, m := readSeq().copy(), map[int][]uint16{}
			for j := range NPre {
				s.Id[1+j] = 1000 + rg.Intn(99000)
				m[1+j] = endRow("emb", s.Id[1+j])
			}
			return inWitness(preAt(d), s, m, et, tt)
		}},
		{"偷工:只换1个词", "rate", seq(func(d Draw, s *Seq, rg *rand.Rand) { s.Id[rg.Intn(T)] = rg.Intn(Vocab) })},
	}
}

func rank(lg []uint16) []int { // 按打分从高到低
	ix := make([]int, len(lg))
	for i := range ix {
		ix[i] = i
	}
	sort.Slice(ix, func(a, b int) bool { return bfv(lg[ix[a]]) > bfv(lg[ix[b]]) })
	return ix
}
func outAttacks(tt Tree) []attack {
	et := endsRoot()
	at := func(f func(d Draw, s *Seq, r *Rows, lg []uint16, rg *rand.Rand)) act { // 改后重新提交
		return func(d Draw, rg *rand.Rand) frontend.Circuit {
			s, r, lg := readSeq().copy(), clone(readRows(31, d.OT)), append([]uint16(nil), readLogits(d.OT)...)
			f(d, &s, r, lg, rg)
			return outWitness(d, s, r, lg, et, tt)
		}
	}
	tweak := func(f func(d Draw, m *OUT, rg *rand.Rand)) act {
		return func(d Draw, rg *rand.Rand) frontend.Circuit {
			m := outWitness(d, readSeq(), readRows(31, d.OT), readLogits(d.OT), et, tt)
			f(d, m, rg)
			return m
		}
	}
	second := func(lg []uint16, id int) int { // 打分严格低于最大值的第一个词
		for _, i := range rank(lg) {
			if bfv(lg[i]) < bfv(lg[id]) {
				return i
			}
		}
		return 0
	}
	hide := func(k int) act { // 输出排名第 k 的词, 并把前面的打分全部压到它以下
		return at(func(d Draw, s *Seq, _ *Rows, lg []uint16, _ *rand.Rand) {
			ix := rank(lg)
			for _, i := range ix[:k] {
				lg[i] = lg[ix[k]]
			}
			s.Id[d.OT+1] = ix[k]
		})
	}
	return []attack{
		{"诚实对照", "accept", at(func(Draw, *Seq, *Rows, []uint16, *rand.Rand) {})},
		{"输出第二名的词", "reject", at(func(d Draw, s *Seq, _ *Rows, lg []uint16, _ *rand.Rand) { s.Id[d.OT+1] = second(lg, s.Id[d.OT+1]) })},
		{"输出随机词", "reject", at(func(d Draw, s *Seq, _ *Rows, _ []uint16, rg *rand.Rand) { s.Id[d.OT+1] = rg.Intn(Vocab) })},
		{"输出随机词,并抬高它的打分", "reject", at(func(d Draw, s *Seq, _ *Rows, lg []uint16, rg *rand.Rand) {
			c := rg.Intn(Vocab)
			lg[c] = tobf(bfv(lg[s.Id[d.OT+1]]) + 1)
			s.Id[d.OT+1] = c
		})},
		{"不算输出层,打分全部编造", "reject", at(func(d Draw, s *Seq, _ *Rows, lg []uint16, rg *rand.Rand) {
			copy(lg, fake(rg, lg))
			s.Id[d.OT+1] = rank(lg)[0]
		})},
		{"打分编造,只算对输出词", "reject", at(func(d Draw, s *Seq, _ *Rows, lg []uint16, rg *rand.Rand) {
			id := s.Id[d.OT+1]
			v := lg[id]
			copy(lg, fake(rg, lg))
			for i := range lg {
				if bfv(lg[i]) > bfv(v) {
					lg[i] = v
				}
			}
			lg[id] = v
		})},
		{"最后一层的行换成上一个词的", "reject", at(func(d Draw, s *Seq, r *Rows, _ []uint16, _ *rand.Rand) { r[0] = readRows(31, d.OT-1)[0] })},
		{"最后一层的行随机编造", "reject", at(func(d Draw, s *Seq, r *Rows, _ []uint16, rg *rand.Rand) { r[0] = fake(rg, r[0]) })},
		{"真正最高分写成无效数值", "reject", at(func(d Draw, s *Seq, _ *Rows, lg []uint16, _ *rand.Rand) {
			c := second(lg, s.Id[d.OT+1])
			for _, i := range rank(lg) {
				if bfv(lg[i]) <= bfv(lg[c]) {
					break
				}
				lg[i] = 0x7fc0
			}
			s.Id[d.OT+1] = c
		})},
		{"放大归一化系数1%", "reject", tweak(func(d Draw, m *OUT, _ *rand.Rand) { m.S = scaleBy(m.S, 101, 100) })},
		{"换用别的归一化行", "reject", tweak(func(d Draw, m *OUT, _ *rand.Rand) { m.G = vars(normRow(3, 1)) })},
		{"换用别的输出头行", "reject", tweak(func(d Draw, m *OUT, _ *rand.Rand) { m.Head[2] = vars(endRow("head", (d.C[1]+1)%Vocab)) })},
		{"把输入长度报小", "reject", tweak(func(d Draw, m *OUT, _ *rand.Rand) { m.P = genP - 40 })},
		{"提交后换打分(根不变)", "reject", func(d Draw, _ *rand.Rand) frontend.Circuit {
			lg := append([]uint16(nil), readLogits(d.OT)...)
			i := 0
			for i == readSeq().Id[d.OT+1] || i == d.C[0] || lg[i]&0x7fff < 2 {
				i++
			}
			lg[i]-- // 未抽中的词差 1 个末位, 只有哈希能发现
			m := outWitness(d, readSeq(), readRows(31, d.OT), lg, et, tt)
			m.Trace = tt[TD][0]
			return m
		}},
		{"偷工:编造30%的打分", "rate", at(func(d Draw, s *Seq, _ *Rows, lg []uint16, rg *rand.Rand) {
			f, id := fake(rg, lg), s.Id[d.OT+1]
			for i := range lg {
				if i != id && rg.Float64() < .3 && bfv(f[i]) <= bfv(lg[id]) {
					lg[i] = f[i]
				}
			}
		})},
		{"已知弱点:输出第2名,只压低第1名的打分", "gap", hide(1)},
		{"同上,但有人点名质询真正的第1名", "reject", func(d Draw, rg *rand.Rand) frontend.Circuit {
			d.C[0] = rank(readLogits(d.OT))[0]
			return hide(1)(d, rg)
		}},
		{"输出第1万名,压低前面全部打分", "rate", hide(10000)},
	}
}
