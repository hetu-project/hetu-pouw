package main

import (
	"math"
	"math/big"
	"math/rand"
	"sort"

	"github.com/consensys/gnark/frontend"
)

func rowA(l, k int, r *Rows) ([]float64, float64) { // 该矩阵的输入行与尺度
	var p []*big.Int
	s := 1.
	if k == 6 {
		p = actP(r[2], r[3])
	} else {
		q, rms := midP(r[1], l)
		f, _ := new(big.Float).SetInt(rms).Float64()
		p, s = q, 64/math.Ldexp(f, -F)
	}
	x := make([]float64, len(p))
	for i := range x {
		f, _ := new(big.Float).SetInt(p[i]).Float64()
		x[i] = math.Ldexp(f, -2*F) * s
	}
	return x, s
}
func dotA(x []float64, l, k, ch int) uint16 {
	t := 0.
	for i, w := range rawW(l, k, ch) {
		t += x[i] * bfv(w)
	}
	return tobf(t)
}

// 丢掉输入里幅值最小的一半, 只算另一半
func half(x []float64) []float64 {
	a := make([]float64, len(x))
	for i, v := range x {
		a[i] = math.Abs(v)
	}
	sort.Float64s(a)
	y := append([]float64(nil), x...)
	for i, v := range x {
		if math.Abs(v) < a[len(a)/2] {
			y[i] = 0
		}
	}
	return y
}
func noiseAttacks(name string, mt, tt Tree) []attack {
	gu := name == "gu"
	wit := func(d Draw, r *Rows) frontend.Circuit {
		if gu {
			return guWitness(d, r, mt, tt)
		}
		return dnWitness(d, r, mt, tt)
	}
	mod := func(f func(d Draw, r *Rows, rg *rand.Rand)) func(Draw, *rand.Rand) frontend.Circuit {
		return func(d Draw, rg *rand.Rand) frontend.Circuit {
			r := clone(readRows(d.L, d.T))
			f(d, r, rg)
			if !gu {
				r[0] = add(r[1], r[4])
			}
			return wit(d, r)
		}
	}
	out := func(r *Rows) [][]uint16 { // 本电路负责的输出行
		if gu {
			return [][]uint16{r[2], r[3]}
		}
		return [][]uint16{r[4]}
	}
	swap := func(frac float64) func(Draw, *rand.Rand) frontend.Circuit { // 用真实分布的错位值顶替
		return mod(func(d Draw, r *Rows, rg *rand.Rand) {
			for _, x := range out(r) {
				for i, v := range roll(x) {
					if rg.Float64() < frac {
						x[i] = v
					}
				}
			}
		})
	}
	st := func(f func(s *NStat, x frontend.Circuit)) func(Draw, *rand.Rand) frontend.Circuit { // 输出错位, 同时篡改证明者自填的量
		return func(d Draw, _ *rand.Rand) frontend.Circuit {
			r := clone(readRows(d.L, d.T))
			for _, x := range out(r) {
				copy(x, roll(x))
			}
			if !gu {
				r[0] = add(r[1], r[4])
			}
			w := wit(d, r)
			if gu {
				f(&w.(*GU).St, w)
			} else {
				f(&w.(*DN).St, w)
			}
			return w
		}
	}
	dots := func(w frontend.Circuit) *[NCh]NDot {
		if gu {
			return &w.(*GU).Dot
		}
		return &w.(*DN).Dot
	}
	big8 := func(x V) V { return new(big.Int).Lsh(x.(*big.Int), 6) }
	l := []attack{
		{"诚实对照", "accept", func(d Draw, _ *rand.Rand) frontend.Circuit { return wit(d, readRows(d.L, d.T)) }},
		{"诚实:不挖矿时精确计算的结果", "accept", mod(func(d Draw, r *Rows, _ *rand.Rand) {
			c := drawA(d)
			for i := range NCh {
				if gu && i < NCh/2 {
					x, _ := rowA(d.L, 4, r)
					r[2][c.G[i]] = dotA(x, d.L, 4, c.G[i])
				} else if gu {
					x, _ := rowA(d.L, 5, r)
					r[3][c.U[i]] = dotA(x, d.L, 5, c.U[i])
				} else {
					x, _ := rowA(d.L, 6, r)
					r[4][c.D[i]] = dotA(x, d.L, 6, c.D[i])
				}
			}
		})},
		{"整段随机编造(不跑模型)", "reject", mod(func(d Draw, r *Rows, rg *rand.Rand) {
			for _, k := range []int{1, 2, 3, 4} {
				r[k] = fake(rg, r[k])
			}
		})},
		{"跳过矩阵乘(真实值错位)", "reject", swap(1)},
		{"整行填零", "rate", mod(func(d Draw, r *Rows, _ *rand.Rand) {
			for _, x := range out(r) {
				clear(x)
			}
		})},
		{"复用相邻token的结果", "reject", mod(func(d Draw, r *Rows, _ *rand.Rand) {
			o := out(readRows(d.L, (d.T+1)%T))
			for i, x := range out(r) {
				copy(x, o[i])
			}
		})},
		{"夸大峰值以放宽门槛", "reject", st(func(s *NStat, _ frontend.Circuit) { s.M = big8(s.M) })},
		{"峰值及其来源一起夸大", "reject", st(func(s *NStat, _ frontend.Circuit) { s.M, s.T = big8(s.M), big8(s.T) })},
		{"夸大范数以放宽门槛", "reject", st(func(s *NStat, _ frontend.Circuit) { s.R = big8(s.R) })},
		{"夸大平方和以放宽门槛", "reject", st(func(s *NStat, _ frontend.Circuit) {
			s.N2 = big8(s.N2)
			s.R = new(big.Int).Sqrt(s.N2.(*big.Int))
		})},
		{"篡改权重行登记的系数", "reject", st(func(_ *NStat, w frontend.Circuit) {
			for i := range dots(w) {
				dots(w)[i].A = big8(dots(w)[i].A)
			}
		})},
		{"换用别的权重行", "reject", func(d Draw, _ *rand.Rand) frontend.Circuit {
			w := wit(d, readRows(d.L, d.T))
			x := dots(w)
			x[0].W, x[1].W = x[1].W, x[0].W
			return w
		}},
		{"提交后换数据(根不变)", "reject", func(d Draw, rg *rand.Rand) frontend.Circuit {
			r := clone(readRows(d.L, d.T))
			k := 4
			if gu {
				k = 2
			}
			r[k][rg.Intn(len(r[k]))] ^= 1
			if !gu {
				r[0] = add(r[1], r[4])
			}
			w := wit(d, r)
			if gu {
				w.(*GU).Trace = tt[TD][0]
			} else {
				w.(*DN).Trace = tt[TD][0]
			}
			return w
		}},
		{"偷工30%的通道", "rate", swap(.3)},
		{"偷工10%的通道", "rate", swap(.1)},
		{"只算最大的一半输入", "rate", mod(func(d Draw, r *Rows, _ *rand.Rand) {
			c := drawA(d)
			ks := []int{6}
			if gu {
				ks = []int{4, 5}
			}
			for _, k := range ks {
				x, _ := rowA(d.L, k, r)
				x = half(x)
				par(NCh, func(i int) {
					switch k {
					case 4:
						r[2][c.G[i]] = dotA(x, d.L, k, c.G[i])
					case 5:
						r[3][c.U[i]] = dotA(x, d.L, k, c.U[i])
					case 6:
						r[4][c.D[i]] = dotA(x, d.L, k, c.D[i])
					}
				})
			}
		})},
	}
	if gu {
		l = append(l, attack{"谎报归一化尺度2%", "reject", func(d Draw, _ *rand.Rand) frontend.Circuit {
			w := guWitness(d, readRows(d.L, d.T), mt, tt)
			w.S = scaleBy(w.S, 102, 100)
			return w
		}})
	} else {
		l = append(l, attack{"残差输出改1个元素", "reject", func(d Draw, rg *rand.Rand) frontend.Circuit {
			r := clone(readRows(d.L, d.T))
			r[0][rg.Intn(H)] += 3
			return wit(d, r)
		}})
	}
	return l
}
